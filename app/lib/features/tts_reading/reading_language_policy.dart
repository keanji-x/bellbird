import '../../core/platform/models/language_registry_gen.dart';

/// Resolved active TTS reading language for the current model and UI locale.
class ReadingLanguageResolution {
  const ReadingLanguageResolution({
    required this.activeCode,
    required this.didFallback,
    this.unsupportedLanguageCode,
  });

  final String activeCode;
  final bool didFallback;
  final String? unsupportedLanguageCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ReadingLanguageResolution &&
          other.activeCode == activeCode &&
          other.didFallback == didFallback &&
          other.unsupportedLanguageCode == unsupportedLanguageCode;

  @override
  int get hashCode =>
      Object.hash(activeCode, didFallback, unsupportedLanguageCode);
}

String _normalizeCode(String raw) {
  return LanguageRegistryGen.canonicalCode(raw) ??
      LanguageRegistryGen.primarySubtag(raw) ??
      raw.trim().toLowerCase();
}

/// Resolves the active TTS reading language from the active model's
/// [supportedLanguages] without hardcoding model IDs or capping to 4 UI locales.
///
/// Priority:
/// 1. Empty [supportedLanguages] (legacy test stubs): returns [uiLanguageCode]
///    with `didFallback: false`.
/// 2. [preferredLanguageCode], if present and supported by the active model.
/// 3. [uiLanguageCode], if supported by the active model.
/// 4. Safe fallback order: `'en'` -> `'zh'` -> `supportedLanguages.first`,
///    with `didFallback: true` and [unsupportedLanguageCode] set.
ReadingLanguageResolution resolveReadingLanguage({
  required List<String> supportedLanguages,
  required String uiLanguageCode,
  String? preferredLanguageCode,
}) {
  final normalizedUi = _normalizeCode(uiLanguageCode);
  if (supportedLanguages.isEmpty) {
    return ReadingLanguageResolution(
      activeCode: normalizedUi.isEmpty ? 'en' : normalizedUi,
      didFallback: false,
    );
  }

  final normalizedSupported =
      LanguageRegistryGen.normalizeSupportedLanguages(supportedLanguages);
  if (normalizedSupported.isEmpty) {
    return ReadingLanguageResolution(
      activeCode: normalizedUi.isEmpty ? 'en' : normalizedUi,
      didFallback: false,
    );
  }

  if (preferredLanguageCode != null && preferredLanguageCode.trim().isNotEmpty) {
    final pref = _normalizeCode(preferredLanguageCode);
    if (normalizedSupported.contains(pref)) {
      return ReadingLanguageResolution(
        activeCode: pref,
        didFallback: false,
      );
    }
  }

  if (normalizedUi.isNotEmpty && normalizedSupported.contains(normalizedUi)) {
    return ReadingLanguageResolution(
      activeCode: normalizedUi,
      didFallback: false,
    );
  }

  final fallback = normalizedSupported.contains('en')
      ? 'en'
      : normalizedSupported.contains('zh')
      ? 'zh'
      : normalizedSupported.first;
  return ReadingLanguageResolution(
    activeCode: fallback,
    didFallback: true,
    unsupportedLanguageCode: normalizedUi.isEmpty ? null : normalizedUi,
  );
}

bool _isRtlRune(int rune) =>
    (rune >= 0x0590 && rune <= 0x05FF) || // Hebrew
    (rune >= 0x0600 && rune <= 0x06FF) || // Arabic
    (rune >= 0x0750 && rune <= 0x077F) || // Arabic Supplement
    (rune >= 0x08A0 && rune <= 0x08FF) || // Arabic Extended-A
    (rune >= 0xFB50 && rune <= 0xFDFF) || // Arabic Presentation Forms-A
    (rune >= 0xFE70 && rune <= 0xFEFF); // Arabic Presentation Forms-B

/// Returns true if [languageCode] is an RTL language in the registry or if
/// [lines] (e.g. custom audition text) contains Arabic/Hebrew RTL characters.
bool isRtlLanguageOrText(String? languageCode, List<String> lines) {
  if (LanguageRegistryGen.lookup(languageCode)?.isRtl == true) {
    return true;
  }
  for (final line in lines) {
    for (final rune in line.runes) {
      if (_isRtlRune(rune)) return true;
    }
  }
  return false;
}

/// Returns true if [languageCode] is a tall Southeast Asian script
/// (`th`, `my`, `km`, `lo`) according to the single-source registry.
bool isTallScriptLanguage(String? languageCode) {
  return LanguageRegistryGen.lookup(languageCode)?.isTallScript == true;
}

/// Returns the native endonym for [code], or its uppercase code for future
/// languages not yet listed in `language_registry.toml`.
String readingLanguageEndonym(String code) {
  final spec = LanguageRegistryGen.lookup(code);
  if (spec != null) return spec.endonym;
  final norm = code.trim();
  return norm.isEmpty ? '' : norm.toUpperCase();
}

/// Formats a compact preview of endonyms for model info summaries.
String formatLanguagePreviewList(List<String> codes, {int maxShown = 4}) {
  if (codes.isEmpty) return '';
  final shown = codes.take(maxShown).map(readingLanguageEndonym).toList();
  final joined = shown.join(' · ');
  return codes.length > maxShown ? '$joined…' : joined;
}
