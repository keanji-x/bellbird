/// Pure-Dart model identity, `bbpack:` source-key parsing, and catalog
/// matching helpers shared across model selection, benchmarking, and model info
/// views.
///
/// Intentionally free of `package:flutter` imports so every rule can be unit
/// tested directly in pure Dart.
library;

const String bbpackSourcePrefix = 'bbpack:';
const String privateFilesSourceKey = 'private_files';
const String localApkSourceKey = 'local_apk';

/// Official `.qtts` filenames bundled inside the APK (`local_apk` source).
const Set<String> officialBundledModelNames = {
  'model.qtts',
  'voxcpm2.qtts',
  'voxcpm_1.5.qtts',
};

/// Strict privacy-safe pattern for `bbpack` pack identifiers surfaced in UI.
final RegExp safePackIdPattern = RegExp(r'^[a-z0-9][a-z0-9_-]{0,63}$');

/// Parsed representation of a `bbpack:<packId>[:<fingerprint>]` source key.
class BbpackSourceKey {
  const BbpackSourceKey({
    required this.packId,
    this.fingerprint,
    required this.partCount,
  });

  final String packId;
  final String? fingerprint;
  final int partCount;

  /// True when the source key has exactly 3 colon-separated segments and a
  /// privacy-safe [packId] matching [safePackIdPattern].
  bool get isStrictPrivacySafe =>
      partCount == 3 &&
      fingerprint != null &&
      safePackIdPattern.hasMatch(packId);

  static BbpackSourceKey? tryParse(String sourceKey) {
    final trimmed = sourceKey.trim();
    if (!trimmed.startsWith(bbpackSourcePrefix)) return null;
    final parts = trimmed.split(':');
    if (parts.length < 2 || parts[1].isEmpty) return null;
    return BbpackSourceKey(
      packId: parts[1],
      fingerprint: parts.length >= 3 ? parts[2] : null,
      partCount: parts.length,
    );
  }
}

/// Returns true when [sourceKey] uses the `bbpack:` prefix.
bool isBbpackSourceKey(String sourceKey) =>
    sourceKey.trim().startsWith(bbpackSourcePrefix);

/// Extracts `packId` from a `bbpack:` source key.
///
/// When [strict] is `true`, requires exactly 3 segments
/// (`bbpack:<packId>:<fingerprint>`) and a [safePackIdPattern]-compliant ID so
/// untrusted or malformed source keys are never surfaced in privacy-sensitive
/// UI labels.
String? parseBbpackPackId(String sourceKey, {bool strict = false}) {
  final parsed = BbpackSourceKey.tryParse(sourceKey);
  if (parsed == null) return null;
  if (strict) {
    return parsed.isStrictPrivacySafe ? parsed.packId : null;
  }
  return parsed.packId;
}

/// Returns the lowercase basename of [raw] with trailing [extension] stripped.
String modelFileStem(String raw, String extension) {
  final normalized = raw.trim().replaceAll('\\', '/');
  final slash = normalized.lastIndexOf('/');
  var base = slash >= 0 ? normalized.substring(slash + 1) : normalized;
  final lowerExt = extension.toLowerCase();
  if (lowerExt.isNotEmpty && base.toLowerCase().endsWith(lowerExt)) {
    base = base.substring(0, base.length - lowerExt.length);
  }
  return base.trim().toLowerCase();
}

/// Returns the `.qtts`-stripped stem for an official APK-bundled model name,
/// or `null` when [rawModelName] is not in [officialBundledModelNames].
String? officialBundledModelStem(String rawModelName) {
  final normalized = rawModelName.trim().replaceAll('\\', '/');
  final slash = normalized.lastIndexOf('/');
  final base = (slash >= 0 ? normalized.substring(slash + 1) : normalized)
      .trim();
  if (!officialBundledModelNames.contains(base)) return null;
  return base.endsWith('.qtts') ? base.substring(0, base.length - 5) : base;
}

/// Returns true when [candidateId] matches a catalog entry's [entryId] or any
/// `.bbpack` target artifact stem (case-insensitive).
bool matchesCatalogEntryIdOrTarget({
  required String candidateId,
  required String entryId,
  Iterable<String> targetFileNames = const [],
}) {
  final candidateLower = candidateId.trim().toLowerCase();
  if (candidateLower.isEmpty) return false;
  final entryLower = entryId.trim().toLowerCase();
  if (entryLower.isNotEmpty && candidateLower == entryLower) {
    return true;
  }
  for (final targetFileName in targetFileNames) {
    final targetStem = modelFileStem(targetFileName, '.bbpack');
    if (targetStem.isNotEmpty && candidateLower == targetStem) {
      return true;
    }
  }
  return false;
}

/// Matches an installed local model (`.bbpack` or bare `.qtts`) against a
/// catalog entry.
///
/// - For `.bbpack`, checks `modelId == entryId` (case-insensitive) and then
///   `packId == stem(target.fileName, '.bbpack')`.
/// - For bare `.qtts`, checks `stem(fileName, '.qtts') == entryId`.
bool installedModelMatchesCatalogEntry({
  required bool isBbpack,
  required String fileName,
  String? modelId,
  String? packId,
  required String entryId,
  Iterable<String> targetFileNames = const [],
}) {
  final entryLower = entryId.trim().toLowerCase();
  if (entryLower.isEmpty) return false;
  if (isBbpack) {
    final normalizedModelId = modelId?.trim().toLowerCase() ?? '';
    if (normalizedModelId.isNotEmpty && normalizedModelId == entryLower) {
      return true;
    }
    final normalizedPackId = packId?.trim().toLowerCase() ?? '';
    if (normalizedPackId.isNotEmpty) {
      for (final targetFileName in targetFileNames) {
        final targetStem = modelFileStem(targetFileName, '.bbpack');
        if (targetStem.isNotEmpty && normalizedPackId == targetStem) {
          return true;
        }
      }
    }
    return false;
  }
  final qttsStem = modelFileStem(fileName, '.qtts');
  return qttsStem.isNotEmpty && qttsStem == entryLower;
}

/// Returns true when the target `(sourceKey, modelName, localFileStamp)` refers
/// to the currently active engine instance.
///
/// For `private_files`, when both stamps are non-empty they must match so a
/// replaced file with the same name is distinguished from the running model.
bool isSameModelTarget({
  required bool engineReady,
  required String activeSourceKey,
  required String activeModelName,
  String activeLocalFileStamp = '',
  required String targetSourceKey,
  required String targetModelName,
  String? targetLocalFileStamp,
}) {
  if (!engineReady) return false;
  final normActiveName = activeModelName.trim();
  final normTargetName = targetModelName.trim();
  if (normActiveName.isEmpty || normTargetName.isEmpty) return false;
  final normActiveSource = activeSourceKey.trim();
  final normTargetSource = targetSourceKey.trim();
  if (normActiveSource != normTargetSource || normActiveName != normTargetName) {
    return false;
  }
  if (normTargetSource == privateFilesSourceKey) {
    final targetStamp = targetLocalFileStamp?.trim() ?? '';
    final activeStamp = activeLocalFileStamp.trim();
    if (targetStamp.isNotEmpty && activeStamp.isNotEmpty) {
      return targetStamp == activeStamp;
    }
  }
  return true;
}

/// Builds a canonical identity key that distinguishes `private_files` models
/// replaced in place with a new [localFileStamp].
String modelIdentityKey({
  required String recordKey,
  required String sourceKey,
  String? localFileStamp,
}) {
  final stamp = localFileStamp?.trim() ?? '';
  if (sourceKey.trim() == privateFilesSourceKey && stamp.isNotEmpty) {
    return '$recordKey#$stamp';
  }
  return recordKey;
}

/// Resolves the initial `selectedLocalFileName` from an active engine status.
String? selectedLocalFileNameFromEngine({
  required bool engineReady,
  required String activeSourceKey,
  required String activeModelName,
}) {
  if (!engineReady) return null;
  final source = activeSourceKey.trim();
  final name = activeModelName.trim();
  if (source == privateFilesSourceKey && name.isNotEmpty) {
    return name;
  }
  return parseBbpackPackId(source);
}

/// True when the active engine model originates outside `filesDir/models/`
/// (i.e. neither `private_files` nor `bbpack:*`) and has no matching local row.
bool isExternalActiveSource({
  required bool engineReady,
  required String activeSourceKey,
  required String activeModelName,
  required bool hasInstalledMatch,
}) {
  if (!engineReady || activeModelName.trim().isEmpty) return false;
  final source = activeSourceKey.trim();
  if (source == privateFilesSourceKey || isBbpackSourceKey(source)) {
    return false;
  }
  return !hasInstalledMatch;
}

/// True when a `.bbpack` was upgraded in place on disk (same `packId`,
/// different `sourceKey`) while the previous version stays loaded in memory.
bool isSupersededActiveBbpack({
  required bool engineReady,
  required String activeSourceKey,
  required String activeModelName,
  required bool hasExactInstalledMatch,
  required Iterable<String?> installedBbpackPackIds,
}) {
  if (!engineReady || activeModelName.trim().isEmpty) return false;
  final activePackId = parseBbpackPackId(activeSourceKey);
  if (activePackId == null || hasExactInstalledMatch) return false;
  return installedBbpackPackIds.any((id) => id == activePackId);
}

/// Collects candidate catalog identifiers for a selected `bbpack:` target from
/// matching installed records and the source key itself.
Set<String> collectBbpackCandidateIds({
  required String selectedSourceKey,
  Iterable<String?> extraCandidateIds = const [],
}) {
  final ids = <String>{};
  for (final raw in extraCandidateIds) {
    final trimmed = raw?.trim() ?? '';
    if (trimmed.isNotEmpty) ids.add(trimmed);
  }
  final packId = parseBbpackPackId(selectedSourceKey);
  if (packId != null) ids.add(packId);
  return ids;
}

/// Pure-Dart privacy-safe model display name resolver.
///
/// Official packs resolve against [catalogEntries] via [resolveDisplayName];
/// user-imported filenames (`private_files`, `external_files`, or unknown
/// sources) always fall back to [localModelFallback].
String resolveSafeModelDisplayLabel<T>({
  required String modelSourceKey,
  required String modelName,
  required Iterable<T> catalogEntries,
  required String Function(T entry) entryIdOf,
  required Iterable<String> Function(T entry) targetFileNamesOf,
  required String Function(T entry) displayNameOf,
  required String localModelFallback,
}) {
  final source = modelSourceKey.trim();
  if (isBbpackSourceKey(source)) {
    final packId = parseBbpackPackId(source, strict: true);
    if (packId != null) {
      for (final entry in catalogEntries) {
        if (matchesCatalogEntryIdOrTarget(
          candidateId: packId,
          entryId: entryIdOf(entry),
          targetFileNames: targetFileNamesOf(entry),
        )) {
          return displayNameOf(entry);
        }
      }
      return packId;
    }
    return localModelFallback;
  }
  if (source == localApkSourceKey) {
    final stem = officialBundledModelStem(modelName);
    if (stem != null) {
      for (final entry in catalogEntries) {
        if (matchesCatalogEntryIdOrTarget(
          candidateId: stem,
          entryId: entryIdOf(entry),
        )) {
          return displayNameOf(entry);
        }
      }
      return stem;
    }
    return localModelFallback;
  }
  return localModelFallback;
}
