import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

enum ModelCapability {
  tts,
  voiceClone,
  musicGeneration,
  unknown;

  static ModelCapability fromWire(String raw) => switch (raw) {
    'tts' => ModelCapability.tts,
    'voice_clone' => ModelCapability.voiceClone,
    'music_generation' => ModelCapability.musicGeneration,
    _ => ModelCapability.unknown,
  };
}

enum ModelCatalogStatus {
  available,
  comingSoon;

  static ModelCatalogStatus? tryFromWire(String raw) => switch (raw) {
    'available' => ModelCatalogStatus.available,
    'coming_soon' => ModelCatalogStatus.comingSoon,
    _ => null,
  };
}

final RegExp _safeIdRegex = RegExp(r'^[a-z0-9][a-z0-9_-]{0,63}$');
final RegExp _safeLanguageCodeRegex = RegExp(r'^[a-z]{2,3}$');
final RegExp _safeFilenameRegex = RegExp(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$');
final RegExp _sha256HexRegex = RegExp(r'^[0-9a-f]{64}$');
final RegExp _forbiddenPercentEscapeRegex = RegExp(
  r'%(00|25|2e|2f|5c)',
  caseSensitive: false,
);
final RegExp _malformedPercentEscapeRegex = RegExp(r'%(?![0-9A-Fa-f]{2})');
final RegExp _controlOrWhitespaceRegex = RegExp(r'[\s\x00-\x1f\x7f]');

const int _maxUrlLength = 1024;
const int _maxRelativePathLength = 512;
const int _maxManifestRawBytes = 262144; // 256 KiB UTF-8

String? _decodeStrictPercentUtf8(String rawPath) {
  final bytes = <int>[];
  var i = 0;
  while (i < rawPath.length) {
    final codeUnit = rawPath.codeUnitAt(i);
    if (codeUnit == 0x25 /* '%' */) {
      if (i + 2 >= rawPath.length) return null;
      final byteVal = int.tryParse(rawPath.substring(i + 1, i + 3), radix: 16);
      if (byteVal == null) return null;
      bytes.add(byteVal);
      i += 3;
    } else if (codeUnit < 0x80) {
      bytes.add(codeUnit);
      i += 1;
    } else {
      // Handle BMP and surrogate pairs cleanly as UTF-8.
      final next =
          (codeUnit >= 0xD800 &&
              codeUnit <= 0xDBFF &&
              i + 1 < rawPath.length &&
              rawPath.codeUnitAt(i + 1) >= 0xDC00 &&
              rawPath.codeUnitAt(i + 1) <= 0xDFFF)
          ? 2
          : 1;
      bytes.addAll(utf8.encode(rawPath.substring(i, i + next)));
      i += next;
    }
  }
  try {
    return utf8.decode(bytes, allowMalformed: false);
  } catch (_) {
    return null;
  }
}

bool _isSafeModelFilename(String name) {
  if (name.isEmpty || name.contains('..')) return false;
  return _safeFilenameRegex.hasMatch(name);
}

bool _isDownloadableModelFilename(String name) {
  if (!_isSafeModelFilename(name)) return false;
  final lower = name.toLowerCase();
  return lower.endsWith('.bbpack') || lower.endsWith('.qtts');
}

bool _isSafeRelativeRepoPath(String path) {
  if (path.isEmpty || path.length > _maxRelativePathLength) return false;
  if (path.startsWith('/') || path.endsWith('/')) return false;
  if (path.contains('\\') || path.contains('%')) return false;
  return path.split('/').every(_isSafeModelFilename);
}

bool _isAllowedBellbirdHttpsUrl(String rawUrl) {
  if (rawUrl.isEmpty || rawUrl.length > _maxUrlLength) return false;
  if (_controlOrWhitespaceRegex.hasMatch(rawUrl)) return false;
  if (rawUrl.contains('\\')) return false;

  final schemeSep = rawUrl.indexOf('://');
  if (schemeSep <= 0) return false;
  final scheme = rawUrl.substring(0, schemeSep).toLowerCase();
  if (scheme != 'https') return false;

  final afterScheme = rawUrl.substring(schemeSep + 3);
  final pathStart = afterScheme.indexOf(RegExp(r'[/?#]'));
  final rawAuthority = pathStart == -1
      ? afterScheme
      : afterScheme.substring(0, pathStart);
  if (rawAuthority.isEmpty ||
      rawAuthority.contains('@') ||
      rawAuthority.contains(':')) {
    return false;
  }

  final uri = Uri.tryParse(rawUrl);
  if (uri == null || !uri.hasAuthority || uri.hasPort) return false;
  if (uri.scheme.toLowerCase() != 'https') return false;
  if (uri.userInfo.isNotEmpty) return false;

  final host = uri.host.toLowerCase();
  if (host.isEmpty) return false;

  final rest = pathStart == -1 ? '' : afterScheme.substring(pathStart);
  final rawPathOnly = rest.split(RegExp(r'[?#]')).first;
  if (_malformedPercentEscapeRegex.hasMatch(rawPathOnly)) return false;
  if (_forbiddenPercentEscapeRegex.hasMatch(rawPathOnly)) return false;
  final decodedPath = _decodeStrictPercentUtf8(rawPathOnly);
  if (decodedPath == null) return false;
  if (decodedPath.contains('\\') ||
      decodedPath.codeUnits.any((c) => c < 0x20 || c == 0x7F)) {
    return false;
  }
  if (rawPathOnly.split('/').any((seg) => seg == '..')) return false;
  if (decodedPath.split('/').any((seg) => seg == '..')) return false;

  return switch (host) {
    'keanji-x.github.io' =>
      rawPathOnly == '/bellbird' || rawPathOnly.startsWith('/bellbird/'),
    'github.com' =>
      rawPathOnly == '/keanji-x/bellbird' ||
          rawPathOnly.startsWith('/keanji-x/bellbird/'),
    'modelscope.cn' || 'www.modelscope.cn' =>
      rawPathOnly == '/models/KeanjiX/bellbird' ||
          rawPathOnly.startsWith('/models/KeanjiX/bellbird/'),
    'huggingface.co' || 'www.huggingface.co' =>
      rawPathOnly == '/xiejiann/bellbird' ||
          rawPathOnly.startsWith('/xiejiann/bellbird/') ||
          rawPathOnly.startsWith('/api/resolve-cache/models/xiejiann/bellbird/'),
    _ => false,
  };
}

class ModelTargetArtifact {
  const ModelTargetArtifact({
    required this.version,
    required this.fileName,
    required this.sizeBytes,
    required this.sha256,
    required this.cnPath,
    required this.intlUrl,
    this.minAppVersionCode = 0,
    this.requiresFp16,
    this.minVtcmMb = 0,
  });

  final String version;
  final String fileName;
  final int sizeBytes;
  final String sha256;
  final String cnPath;
  final String intlUrl;
  final int minAppVersionCode;
  final bool? requiresFp16;
  final int minVtcmMb;

  /// True when the target artifact can be downloaded directly inside the app
  /// (`.qtts` or `.bbpack` with a valid SHA-256 digest).
  bool get isDirectDownload {
    final lower = fileName.toLowerCase();
    return (lower.endsWith('.qtts') || lower.endsWith('.bbpack')) &&
        _sha256HexRegex.hasMatch(sha256);
  }

  static ModelTargetArtifact? tryFromMap(Object? raw) {
    if (raw is! Map) return null;
    final version = raw['version'];
    final fileName = raw['fileName'];
    final sizeBytes = raw['sizeBytes'];
    final sha256 = raw['sha256'];
    final cnPath = raw['cnPath'];
    final intlUrl = raw['intlUrl'];
    int minAppVersionCode = 0;
    if (raw.containsKey('minAppVersionCode')) {
      final rawMinCode = raw['minAppVersionCode'];
      if (rawMinCode is! int || rawMinCode < 0) return null;
      minAppVersionCode = rawMinCode;
    }
    bool? requiresFp16;
    if (raw.containsKey('requiresFp16')) {
      final rawFp16 = raw['requiresFp16'];
      if (rawFp16 is! bool) return null;
      requiresFp16 = rawFp16;
    }
    int minVtcmMb = 0;
    if (raw.containsKey('minVtcmMb')) {
      final rawVtcm = raw['minVtcmMb'];
      if (rawVtcm is! int || rawVtcm < 0 || rawVtcm > 64) return null;
      minVtcmMb = rawVtcm;
    }

    if (version is! String || version.isEmpty) return null;
    if (fileName is! String || !_isDownloadableModelFilename(fileName)) return null;
    if (sizeBytes is! int || sizeBytes < 0) return null;
    if (sha256 is! String) return null;
    if (cnPath is! String) return null;
    if (cnPath.isNotEmpty && !_isSafeRelativeRepoPath(cnPath)) return null;
    if (intlUrl is! String) return null;
    if (intlUrl.isNotEmpty && !_isAllowedBellbirdHttpsUrl(intlUrl)) return null;
    final hasDownloadSource = cnPath.isNotEmpty || intlUrl.isNotEmpty;
    if (hasDownloadSource) {
      if (!_sha256HexRegex.hasMatch(sha256)) return null;
    } else if (sha256.isNotEmpty && !_sha256HexRegex.hasMatch(sha256)) {
      return null;
    }

    return ModelTargetArtifact(
      version: version,
      fileName: fileName,
      sizeBytes: sizeBytes,
      sha256: sha256,
      cnPath: cnPath,
      intlUrl: intlUrl,
      minAppVersionCode: minAppVersionCode,
      requiresFp16: requiresFp16,
      minVtcmMb: minVtcmMb,
    );
  }
}

class ModelCatalogEntry {
  const ModelCatalogEntry({
    required this.id,
    required this.name,
    required this.sizeBytes,
    required this.capabilities,
    this.languages = const [],
    required this.status,
    required this.targets,
  });

  final String id;
  final String name;
  final int sizeBytes;
  final List<ModelCapability> capabilities;
  final List<String> languages;
  final ModelCatalogStatus status;
  final Map<String, ModelTargetArtifact> targets;

  /// True for coming-soon music placeholders localized by capability rather than ID.
  bool get isComingSoonMusicPlaceholder =>
      status == ModelCatalogStatus.comingSoon &&
      capabilities.contains(ModelCapability.musicGeneration);

  static ModelCatalogEntry? tryFromMap(Object? raw) {
    if (raw is! Map) return null;
    final id = raw['id'];
    final name = raw['name'];
    final sizeBytes = raw['sizeBytes'];
    final rawCaps = raw['capabilities'];
    final rawStatus = raw['status'];
    final rawTargets = raw['targets'];

    if (id is! String || !_safeIdRegex.hasMatch(id)) return null;
    if (name is! String || name.trim().isEmpty) return null;
    if (sizeBytes is! int || sizeBytes < 0) return null;
    if (rawCaps is! List) return null;
    final capabilities = <ModelCapability>[];
    for (final cap in rawCaps) {
      if (cap is! String || cap.isEmpty) return null;
      capabilities.add(ModelCapability.fromWire(cap));
    }
    List<String> languages = const [];
    if (raw.containsKey('languages')) {
      final rawLangs = raw['languages'];
      if (rawLangs is! List || rawLangs.isEmpty) return null;
      final seen = <String>{};
      final parsedLangs = <String>[];
      for (final item in rawLangs) {
        if (item is! String || !_safeLanguageCodeRegex.hasMatch(item)) {
          return null;
        }
        if (!seen.add(item)) return null;
        parsedLangs.add(item);
      }
      languages = List.unmodifiable(parsedLangs);
    }
    if (rawStatus is! String) return null;
    final status = ModelCatalogStatus.tryFromWire(rawStatus);
    if (status == null) return null;
    if (rawTargets is! Map) return null;

    final targets = <String, ModelTargetArtifact>{};
    for (final entry in rawTargets.entries) {
      final key = entry.key;
      if (key is! String || !_safeIdRegex.hasMatch(key)) return null;
      final artifact = ModelTargetArtifact.tryFromMap(entry.value);
      if (artifact == null) return null;
      targets[key] = artifact;
    }

    return ModelCatalogEntry(
      id: id,
      name: name,
      sizeBytes: sizeBytes,
      capabilities: List.unmodifiable(capabilities),
      languages: languages,
      status: status,
      targets: Map.unmodifiable(targets),
    );
  }
}

class ModelCatalog {
  const ModelCatalog({
    required this.schemaVersion,
    required this.updatedAt,
    required this.models,
  });

  static const int supportedSchemaVersion = 1;

  /// Empty initial catalog used before `assets/models.json` is loaded.
  static const ModelCatalog empty = ModelCatalog(
    schemaVersion: supportedSchemaVersion,
    updatedAt: '',
    models: [],
  );

  /// Shared runtime catalog holder updated from `assets/models.json` and any
  /// valid remote catalog parsed by [ModelSelectionPage].
  static final ValueNotifier<ModelCatalog> activeNotifier =
      ValueNotifier<ModelCatalog>(empty);

  static bool _hasRemoteActive = false;
  static ModelCatalog? _bundledCatalog;
  static Future<ModelCatalog>? _bundledLoadFuture;

  /// Current active catalog snapshot for synchronous display-label lookup.
  static ModelCatalog get active => activeNotifier.value;

  /// Last successfully parsed `assets/models.json` snapshot (never polluted by
  /// remote catalogs).
  static ModelCatalog get bundled => _bundledCatalog ?? empty;

  /// Updates [active]. A bundled load never overwrites a newer remote catalog.
  static void updateActive(ModelCatalog catalog, {bool isRemote = false}) {
    if (isRemote) {
      _hasRemoteActive = true;
      activeNotifier.value = catalog;
      return;
    }
    if (!_hasRemoteActive) {
      activeNotifier.value = catalog;
    }
  }

  /// Loads and parses `assets/models.json` once, populates [active] when no
  /// remote catalog is active, and always returns the bundled asset catalog.
  static Future<ModelCatalog> ensureBundledLoaded() {
    final cached = _bundledCatalog;
    if (cached != null) return Future<ModelCatalog>.value(cached);
    final existing = _bundledLoadFuture;
    if (existing != null) return existing;
    final future = () async {
      try {
        final raw = await rootBundle.loadString('assets/models.json');
        final parsed = tryParseJson(raw);
        if (parsed != null) {
          _bundledCatalog = parsed;
          updateActive(parsed);
          return parsed;
        }
        _bundledLoadFuture = null;
      } catch (_) {
        _bundledLoadFuture = null;
      }
      return empty;
    }();
    _bundledLoadFuture = future;
    return future;
  }

  /// Resets the shared runtime catalog state for unit/widget test isolation.
  @visibleForTesting
  static void resetActiveForTest() {
    _hasRemoteActive = false;
    _bundledCatalog = null;
    _bundledLoadFuture = null;
    rootBundle.evict('assets/models.json');
    activeNotifier.value = empty;
  }

  final int schemaVersion;
  final String updatedAt;
  final List<ModelCatalogEntry> models;

  static ModelCatalog? tryParseJson(String raw) {
    if (raw.isEmpty ||
        raw.length > _maxManifestRawBytes ||
        utf8.encode(raw).length > _maxManifestRawBytes) {
      return null;
    }
    final Object? decoded;
    try {
      decoded = jsonDecode(raw);
    } catch (_) {
      return null;
    }
    if (decoded is! Map) return null;
    final schemaVersion = decoded['schemaVersion'];
    final updatedAt = decoded['updatedAt'];
    final rawModels = decoded['models'];
    if (schemaVersion is! int || schemaVersion != supportedSchemaVersion) {
      return null;
    }
    if (updatedAt is! String || updatedAt.isEmpty) return null;
    if (rawModels is! List || rawModels.isEmpty) return null;

    final models = <ModelCatalogEntry>[];
    for (final rawModel in rawModels) {
      final entry = ModelCatalogEntry.tryFromMap(rawModel);
      if (entry == null) return null;
      models.add(entry);
    }

    return ModelCatalog(
      schemaVersion: schemaVersion,
      updatedAt: updatedAt,
      models: List.unmodifiable(models),
    );
  }
}
