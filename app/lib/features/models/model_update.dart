/// Pure-Dart fail-closed model version comparison and update resolution.
library;

import '../../core/platform/model_store_bridge_api.dart';
import '../../core/platform/models/model_guide_info.dart';
import 'model_catalog.dart';
import 'model_identity.dart';

final RegExp _strictModelVersionRegex = RegExp(
  r'^(?:([a-z0-9][a-z0-9_-]*)-)?v(0|[1-9][0-9]{0,8})$',
);

/// Strict `[<prefix>-]v<non-negative-int>` version tuple.
typedef ParsedModelVersion = ({String prefix, int number});

/// Strictly parses [raw] after `trim().toLowerCase()`; returns `null`
/// (fail-closed) for empty, suffixed (`-rc1`, `-dev`), dotted, leading-zero,
/// or out-of-range strings.
ParsedModelVersion? parseModelVersion(String? raw) {
  if (raw == null) return null;
  final m = _strictModelVersionRegex.firstMatch(raw.trim().toLowerCase());
  if (m == null) return null;
  final number = int.tryParse(m.group(2)!);
  if (number == null) return null;
  return (prefix: m.group(1) ?? '', number: number);
}

/// True only when both versions parse strictly, share the same prefix, and
/// [remoteVersion] has a strictly greater integer version number.
bool isRemoteVersionNewer({
  required String? installedVersion,
  required String? remoteVersion,
}) {
  final installed = parseModelVersion(installedVersion);
  final remote = parseModelVersion(remoteVersion);
  return installed != null &&
      remote != null &&
      installed.prefix == remote.prefix &&
      remote.number > installed.number;
}

/// Resolves the best downloadable catalog target for [guide].
ModelTargetArtifact? resolveCatalogTargetForDevice(
  ModelCatalogEntry? entry,
  DeviceModelGuideInfo guide,
) {
  if (entry == null) return null;
  final arch = guide.hexagonArch.trim();
  final artifact = arch.isNotEmpty
      ? entry.targets[arch]
      : (guide.isLiteRtEligible ? entry.targets['litert_npu'] : null);
  if (artifact == null) return null;
  if (artifact.requiresFp16 == true &&
      guide.nativeFp16.trim().toLowerCase() != 'supported') {
    return null;
  }
  if (artifact.minVtcmMb > 0 &&
      (guide.physicalVtcmMb == 0 || guide.physicalVtcmMb < artifact.minVtcmMb)) {
    return null;
  }
  return artifact;
}

class InstalledModelUpdate {
  const InstalledModelUpdate({
    required this.target,
    required this.remoteVersion,
  });

  final ModelTargetArtifact target;
  final String remoteVersion;
}

/// Returns an [InstalledModelUpdate] when [item] is a compatible accelerated
/// `.bbpack` with a strictly newer, architecture-matching `.bbpack` artifact
/// in [catalog] for [guide]. Surfaces updates even when `minAppVersionCode`
/// exceeds `guide.appVersionCode` so tap-time app-upgrade gating can inform
/// the user without starting a download.
InstalledModelUpdate? resolveAvailableModelUpdate({
  required InstalledLocalModel item,
  required ModelCatalog catalog,
  required DeviceModelGuideInfo guide,
}) {
  if (!item.isBbpack || !item.compatible || !item.hasAccel) return null;
  if (guide.chipSupportState != ChipSupportState.supported) return null;

  final installedArch = item.targetArch?.trim().toLowerCase() ?? '';
  if (installedArch.isEmpty || installedArch == 'cpu') return null;
  final deviceArch = guide.hexagonArch.trim().toLowerCase();
  if (deviceArch.isNotEmpty) {
    if (installedArch != deviceArch) return null;
  } else if (installedArch != 'litert_npu' && installedArch != 'litert') {
    return null;
  }

  for (final entry in catalog.models) {
    if (entry.status != ModelCatalogStatus.available) continue;
    if (!installedModelMatchesCatalogEntry(
      isBbpack: item.isBbpack,
      fileName: item.fileName,
      modelId: item.modelId,
      packId: item.packId,
      entryId: entry.id,
      targetFileNames: entry.targets.values.map((t) => t.fileName),
    )) {
      continue;
    }
    final target = resolveCatalogTargetForDevice(entry, guide);
    if (target == null ||
        !target.isDirectDownload ||
        !target.fileName.toLowerCase().endsWith('.bbpack') ||
        (target.cnPath.isEmpty && target.intlUrl.isEmpty)) {
      return null;
    }
    if (!isRemoteVersionNewer(
      installedVersion: item.version,
      remoteVersion: target.version,
    )) {
      return null;
    }
    return InstalledModelUpdate(
      target: target,
      remoteVersion: target.version.trim(),
    );
  }
  return null;
}
