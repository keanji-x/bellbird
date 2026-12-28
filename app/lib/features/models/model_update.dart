/// Pure-Dart fail-closed model version comparison and update resolution helpers.
///
/// Intentionally free of `package:flutter` imports so every rule can be reused
/// across controllers, pages, and unit tests.
library;

import '../../core/platform/model_store_bridge_api.dart';
import '../../core/platform/models/model_guide_info.dart';
import 'model_catalog.dart';
import 'model_identity.dart';

final RegExp _strictModelVersionRegex = RegExp(
  r'^(?:([a-z0-9][a-z0-9_-]*)-)?v(0|[1-9][0-9]{0,8})$',
);

/// Parsed strict model version of the form `[<prefix>-]v<non-negative-int>`.
class ParsedModelVersion {
  const ParsedModelVersion({required this.prefix, required this.number});

  /// Lowercase prefix without trailing `-`, or empty string for bare `v<N>`.
  final String prefix;

  /// Non-negative canonical integer version without leading zeros.
  final int number;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is ParsedModelVersion &&
          other.prefix == prefix &&
          other.number == number);

  @override
  int get hashCode => Object.hash(prefix, number);

  @override
  String toString() => prefix.isEmpty ? 'v$number' : '$prefix-v$number';
}

/// Strictly parses [raw] after `trim().toLowerCase()`.
///
/// Returns `null` (fail-closed) for empty strings, suffixes like `-rc1`/`-dev`,
/// dotted versions, leading zeros (e.g. `v04`), oversized numbers, or any
/// disallowed characters.
ParsedModelVersion? parseModelVersion(String? raw) {
  if (raw == null) return null;
  final normalized = raw.trim().toLowerCase();
  if (normalized.isEmpty) return null;
  final match = _strictModelVersionRegex.firstMatch(normalized);
  if (match == null) return null;
  final number = int.tryParse(match.group(2)!);
  if (number == null) return null;
  return ParsedModelVersion(prefix: match.group(1) ?? '', number: number);
}

/// Returns `true` only when both versions parse strictly, share the exact same
/// prefix, and [remoteVersion] has a strictly greater integer version number.
bool isRemoteVersionNewer({
  required String? installedVersion,
  required String? remoteVersion,
}) {
  final installed = parseModelVersion(installedVersion);
  final remote = parseModelVersion(remoteVersion);
  if (installed == null || remote == null) return false;
  return installed.prefix == remote.prefix && remote.number > installed.number;
}

/// Resolves the best downloadable catalog target for [guide].
///
/// - Qualcomm devices with a non-empty `hexagonArch` strictly match
///   `entry.targets[hexagonArch]` and never fall back to `litert_npu`.
/// - Non-Qualcomm devices eligible for LiteRT (`guide.isLiteRtEligible`) match
///   `entry.targets['litert_npu']`.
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
      (guide.physicalVtcmMb == 0 ||
          guide.physicalVtcmMb < artifact.minVtcmMb)) {
    return null;
  }
  return artifact;
}

/// Immutable descriptor of a verified newer remote artifact for an installed
/// `.bbpack` model.
class InstalledModelUpdate {
  const InstalledModelUpdate({
    required this.entry,
    required this.target,
    required this.installedVersion,
    required this.remoteVersion,
  });

  final ModelCatalogEntry entry;
  final ModelTargetArtifact target;
  final String installedVersion;
  final String remoteVersion;
}

/// Returns an [InstalledModelUpdate] when [item] has a strictly newer,
/// architecture-matching direct-download artifact in [catalog] for [guide].
///
/// Note: returns the update even when `target.minAppVersionCode >
/// guide.appVersionCode` (or unknown app version code) so the UI can surface
/// the update entry and enforce the existing app-upgrade gate on tap without
/// starting a download.
InstalledModelUpdate? resolveAvailableModelUpdate({
  required InstalledLocalModel item,
  required ModelCatalog catalog,
  required DeviceModelGuideInfo guide,
}) {
  if (!item.isBbpack || !item.compatible || !item.hasAccel) return null;
  if (guide.chipSupportState != ChipSupportState.supported) return null;

  final installedArch = item.targetArch?.trim().toLowerCase() ?? '';
  if (installedArch.isEmpty || installedArch == 'cpu') return null;
  final deviceHexagonArch = guide.hexagonArch.trim().toLowerCase();
  if (deviceHexagonArch.isNotEmpty) {
    if (installedArch != deviceHexagonArch) return null;
  } else if (installedArch != 'litert_npu' && installedArch != 'litert') {
    return null;
  }

  ModelCatalogEntry? matchedEntry;
  for (final entry in catalog.models) {
    if (entry.status != ModelCatalogStatus.available) continue;
    if (installedModelMatchesCatalogEntry(
      isBbpack: item.isBbpack,
      fileName: item.fileName,
      modelId: item.modelId,
      packId: item.packId,
      entryId: entry.id,
      targetFileNames: entry.targets.values.map((t) => t.fileName),
    )) {
      matchedEntry = entry;
      break;
    }
  }
  if (matchedEntry == null) return null;

  final target = resolveCatalogTargetForDevice(matchedEntry, guide);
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
    entry: matchedEntry,
    target: target,
    installedVersion: item.version!.trim(),
    remoteVersion: target.version.trim(),
  );
}

/// Computes available updates across [installed], keyed by `item.fileName`.
Map<String, InstalledModelUpdate> resolveAvailableModelUpdates({
  required List<InstalledLocalModel> installed,
  required ModelCatalog catalog,
  required DeviceModelGuideInfo guide,
}) {
  final updates = <String, InstalledModelUpdate>{};
  for (final item in installed) {
    final update = resolveAvailableModelUpdate(
      item: item,
      catalog: catalog,
      guide: guide,
    );
    if (update != null && item.fileName.isNotEmpty) {
      updates[item.fileName] = update;
    }
  }
  return Map.unmodifiable(updates);
}
