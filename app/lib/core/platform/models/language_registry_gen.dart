// AUTO-GENERATED from crates/voice-models/language_registry.toml. DO NOT EDIT BY HAND.
// Regenerate with: python3 scripts/gen_language_registry.py --write
// Verify sync with: python3 scripts/gen_language_registry.py --check

enum LanguageScriptClass { cjk, spaced, unspacedSeasia, rtl }

class LanguageMetadata {
  const LanguageMetadata({
    required this.code,
    required this.defaultRegion,
    required this.endonym,
    required this.scriptClass,
    required this.sampleText,
  });

  final String code;
  final String defaultRegion;
  final String endonym;
  final LanguageScriptClass scriptClass;
  final String sampleText;

  bool get isRtl => scriptClass == LanguageScriptClass.rtl;
  bool get isTallScript => scriptClass == LanguageScriptClass.unspacedSeasia;
}

abstract final class LanguageRegistryGen {
  static const List<String> defaultSupportedLanguages = ['zh', 'en'];

  static final RegExp _futureTagRe = RegExp(r'^[a-z]{2,3}$');

  static const LanguageMetadata _zh = LanguageMetadata(code: 'zh', defaultRegion: 'CN', endonym: '简体中文', scriptClass: LanguageScriptClass.cjk, sampleText: '夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。');
  static const LanguageMetadata _en = LanguageMetadata(code: 'en', defaultRegion: 'US', endonym: 'English', scriptClass: LanguageScriptClass.spaced, sampleText: 'The evening breeze drifted gently across the quiet cobblestone street.');
  static const LanguageMetadata _th = LanguageMetadata(code: 'th', defaultRegion: 'TH', endonym: 'ไทย', scriptClass: LanguageScriptClass.unspacedSeasia, sampleText: 'สายลมยามเย็นพัดผ่านถนนสายเงียบสงบ แสงอาทิตย์ลับขอบฟ้าอย่างอ่อนโยน');
  static const LanguageMetadata _es = LanguageMetadata(code: 'es', defaultRegion: 'ES', endonym: 'Español', scriptClass: LanguageScriptClass.spaced, sampleText: 'La brisa de la tarde cruzó suavemente la calle tranquila de piedra.');
  static const LanguageMetadata _ja = LanguageMetadata(code: 'ja', defaultRegion: 'JP', endonym: '日本語', scriptClass: LanguageScriptClass.cjk, sampleText: '夕暮れの風が静かな石畳の路地を優しく通り抜けていきました。');
  static const LanguageMetadata _ko = LanguageMetadata(code: 'ko', defaultRegion: 'KR', endonym: '한국어', scriptClass: LanguageScriptClass.spaced, sampleText: '저녁 바람이 조용한 돌길 위로 부드럽게 불어 지나갔습니다.');
  static const LanguageMetadata _de = LanguageMetadata(code: 'de', defaultRegion: 'DE', endonym: 'Deutsch', scriptClass: LanguageScriptClass.spaced, sampleText: 'Die milde Abendbrise zog leise über die ruhige Kopfsteinpflasterstraße.');
  static const LanguageMetadata _fr = LanguageMetadata(code: 'fr', defaultRegion: 'FR', endonym: 'Français', scriptClass: LanguageScriptClass.spaced, sampleText: 'La brise du soir glissait doucement le long de la rue pavée.');
  static const LanguageMetadata _vi = LanguageMetadata(code: 'vi', defaultRegion: 'VN', endonym: 'Tiếng Việt', scriptClass: LanguageScriptClass.spaced, sampleText: 'Làn gió chiều nhẹ nhàng thổi qua con phố đá yên tĩnh.');
  static const LanguageMetadata _id = LanguageMetadata(code: 'id', defaultRegion: 'ID', endonym: 'Bahasa Indonesia', scriptClass: LanguageScriptClass.spaced, sampleText: 'Angin sore berembus lembut menyusuri jalan batu yang tenang.');
  static const LanguageMetadata _ar = LanguageMetadata(code: 'ar', defaultRegion: 'SA', endonym: 'العربية', scriptClass: LanguageScriptClass.rtl, sampleText: 'هبّ نسيم المساء بهدوء عبر الطريق المرصوف بالحجارة الهادئ.');
  static const LanguageMetadata _ru = LanguageMetadata(code: 'ru', defaultRegion: 'RU', endonym: 'Русский', scriptClass: LanguageScriptClass.spaced, sampleText: 'Вечерний ветер тихо пролетал над спокойной мощеной улицей.');
  static const LanguageMetadata _pt = LanguageMetadata(code: 'pt', defaultRegion: 'BR', endonym: 'Português', scriptClass: LanguageScriptClass.spaced, sampleText: 'A brisa da tarde soprou suavemente pela rua silenciosa de pedra.');
  static const LanguageMetadata _it = LanguageMetadata(code: 'it', defaultRegion: 'IT', endonym: 'Italiano', scriptClass: LanguageScriptClass.spaced, sampleText: 'La brezza della sera scivolava leggera lungo la via silenziosa.');
  static const LanguageMetadata _tr = LanguageMetadata(code: 'tr', defaultRegion: 'TR', endonym: 'Türkçe', scriptClass: LanguageScriptClass.spaced, sampleText: 'Akşam rüzgarı sessiz taş sokağın üzerinden usulca geçti.');
  static const LanguageMetadata _pl = LanguageMetadata(code: 'pl', defaultRegion: 'PL', endonym: 'Polski', scriptClass: LanguageScriptClass.spaced, sampleText: 'Wieczorny wiatr delikatnie przepływał cichą brukowaną ulicą.');
  static const LanguageMetadata _nl = LanguageMetadata(code: 'nl', defaultRegion: 'NL', endonym: 'Nederlands', scriptClass: LanguageScriptClass.spaced, sampleText: 'De avondbries waaide zachtjes door de stille geplaveide straat.');
  static const LanguageMetadata _hi = LanguageMetadata(code: 'hi', defaultRegion: 'IN', endonym: 'हिन्दी', scriptClass: LanguageScriptClass.spaced, sampleText: 'शाम की हल्की हवा शांत पत्थरों वाली गली से धीरे-धीरे गुज़र गई।');
  static const LanguageMetadata _ms = LanguageMetadata(code: 'ms', defaultRegion: 'MY', endonym: 'Bahasa Melayu', scriptClass: LanguageScriptClass.spaced, sampleText: 'Bayu petang bertiup lembut menyusuri lorong batu yang sunyi.');
  static const LanguageMetadata _tl = LanguageMetadata(code: 'tl', defaultRegion: 'PH', endonym: 'Tagalog', scriptClass: LanguageScriptClass.spaced, sampleText: 'Marahang umihip ang hangin ng gabi sa tahimik na kalsadang bato.');
  static const LanguageMetadata _sv = LanguageMetadata(code: 'sv', defaultRegion: 'SE', endonym: 'Svenska', scriptClass: LanguageScriptClass.spaced, sampleText: 'Kvällsbrisen svepte stilla över den tysta kullerstensgatan.');
  static const LanguageMetadata _da = LanguageMetadata(code: 'da', defaultRegion: 'DK', endonym: 'Dansk', scriptClass: LanguageScriptClass.spaced, sampleText: 'Aftenbrisen gled stille hen over den rolige brostensgade.');
  static const LanguageMetadata _fi = LanguageMetadata(code: 'fi', defaultRegion: 'FI', endonym: 'Suomi', scriptClass: LanguageScriptClass.spaced, sampleText: 'Iltatuuli kulki lempeästi hiljaisen mukulakivikadun halki.');
  static const LanguageMetadata _no = LanguageMetadata(code: 'no', defaultRegion: 'NO', endonym: 'Norsk', scriptClass: LanguageScriptClass.spaced, sampleText: 'Kveldsbrisen strøk stille gjennom den rolige brosteinsgaten.');
  static const LanguageMetadata _el = LanguageMetadata(code: 'el', defaultRegion: 'GR', endonym: 'Ελληνικά', scriptClass: LanguageScriptClass.spaced, sampleText: 'Το απογευματινό αεράκι πέρασε απαλά από το ήσυχο πλακόστρωτο δρομάκι.');
  static const LanguageMetadata _he = LanguageMetadata(code: 'he', defaultRegion: 'IL', endonym: 'עברית', scriptClass: LanguageScriptClass.rtl, sampleText: 'רוח הערב חלפה ברכות לאורך הרחוב השקט והמרוצף באבן.');
  static const LanguageMetadata _sw = LanguageMetadata(code: 'sw', defaultRegion: 'KE', endonym: 'Kiswahili', scriptClass: LanguageScriptClass.spaced, sampleText: 'Upepo wa jioni ulipita kwa upole katika barabara tulivu ya mawe.');
  static const LanguageMetadata _my = LanguageMetadata(code: 'my', defaultRegion: 'MM', endonym: 'မြန်မာ', scriptClass: LanguageScriptClass.unspacedSeasia, sampleText: 'ညနေခင်းလေပြည်သည် တိတ်ဆိတ်သော ကျောက်ခင်းလမ်းပေါ်သို့ ညင်သာစွာ တိုက်ခတ်နေသည်။');
  static const LanguageMetadata _km = LanguageMetadata(code: 'km', defaultRegion: 'KH', endonym: 'ខ្មែរ', scriptClass: LanguageScriptClass.unspacedSeasia, sampleText: 'ខ្យល់ល្ងាចបក់កាត់ផ្លូវថ្មដ៏ស្ងប់ស្ងាត់យ៉ាងស្រាលស្រទន់។');
  static const LanguageMetadata _lo = LanguageMetadata(code: 'lo', defaultRegion: 'LA', endonym: 'ລາວ', scriptClass: LanguageScriptClass.unspacedSeasia, sampleText: 'ສາຍລົມຍາມແລງພັດຜ່ານຖະໜົນຫີນທີ່ງຽບສະຫງົບຢ່າງອ່ອນໂຍນ.');

  static const List<LanguageMetadata> all = [
    _zh,
    _en,
    _th,
    _es,
    _ja,
    _ko,
    _de,
    _fr,
    _vi,
    _id,
    _ar,
    _ru,
    _pt,
    _it,
    _tr,
    _pl,
    _nl,
    _hi,
    _ms,
    _tl,
    _sv,
    _da,
    _fi,
    _no,
    _el,
    _he,
    _sw,
    _my,
    _km,
    _lo,
  ];

  static const Map<String, LanguageMetadata> byCode = {
    'zh': _zh,
    'en': _en,
    'th': _th,
    'es': _es,
    'ja': _ja,
    'ko': _ko,
    'de': _de,
    'fr': _fr,
    'vi': _vi,
    'id': _id,
    'ar': _ar,
    'ru': _ru,
    'pt': _pt,
    'it': _it,
    'tr': _tr,
    'pl': _pl,
    'nl': _nl,
    'hi': _hi,
    'ms': _ms,
    'tl': _tl,
    'sv': _sv,
    'da': _da,
    'fi': _fi,
    'no': _no,
    'el': _el,
    'he': _he,
    'sw': _sw,
    'my': _my,
    'km': _km,
    'lo': _lo,
  };

  static const Map<String, String> aliasToCode = {
    'zh': 'zh',
    'zho': 'zh',
    'cmn': 'zh',
    'en': 'en',
    'eng': 'en',
    'th': 'th',
    'tha': 'th',
    'es': 'es',
    'spa': 'es',
    'ja': 'ja',
    'jpn': 'ja',
    'ko': 'ko',
    'kor': 'ko',
    'de': 'de',
    'deu': 'de',
    'ger': 'de',
    'fr': 'fr',
    'fra': 'fr',
    'fre': 'fr',
    'vi': 'vi',
    'vie': 'vi',
    'id': 'id',
    'ind': 'id',
    'in': 'id',
    'ar': 'ar',
    'ara': 'ar',
    'ru': 'ru',
    'rus': 'ru',
    'pt': 'pt',
    'por': 'pt',
    'it': 'it',
    'ita': 'it',
    'tr': 'tr',
    'tur': 'tr',
    'pl': 'pl',
    'pol': 'pl',
    'nl': 'nl',
    'nld': 'nl',
    'dut': 'nl',
    'hi': 'hi',
    'hin': 'hi',
    'ms': 'ms',
    'msa': 'ms',
    'may': 'ms',
    'tl': 'tl',
    'tgl': 'tl',
    'fil': 'tl',
    'sv': 'sv',
    'swe': 'sv',
    'da': 'da',
    'dan': 'da',
    'fi': 'fi',
    'fin': 'fi',
    'no': 'no',
    'nor': 'no',
    'nb': 'no',
    'nn': 'no',
    'nob': 'no',
    'nno': 'no',
    'el': 'el',
    'ell': 'el',
    'gre': 'el',
    'he': 'he',
    'heb': 'he',
    'iw': 'he',
    'sw': 'sw',
    'swa': 'sw',
    'my': 'my',
    'mya': 'my',
    'bur': 'my',
    'km': 'km',
    'khm': 'km',
    'lo': 'lo',
    'lao': 'lo',
  };

  static String? primarySubtag(String? tag) {
    if (tag == null) return null;
    final norm = tag.trim().toLowerCase();
    if (norm.isEmpty) return null;
    final dashIdx = norm.indexOf('-');
    final underIdx = norm.indexOf('_');
    var sep = -1;
    if (dashIdx >= 0 && underIdx >= 0) {
      sep = dashIdx < underIdx ? dashIdx : underIdx;
    } else if (dashIdx >= 0) {
      sep = dashIdx;
    } else if (underIdx >= 0) {
      sep = underIdx;
    }
    final sub = sep >= 0 ? norm.substring(0, sep) : norm;
    return sub.isEmpty ? null : sub;
  }

  static String? canonicalCode(String? tag) {
    final sub = primarySubtag(tag);
    if (sub == null) return null;
    return aliasToCode[sub];
  }

  static LanguageMetadata? lookup(String? tag) {
    final code = canonicalCode(tag);
    return code == null ? null : byCode[code];
  }

  static List<String> normalizeSupportedLanguages(Iterable<Object?> raw) {
    final seen = <String>{};
    final out = <String>[];
    for (final item in raw) {
      if (item is! String) continue;
      final sub = primarySubtag(item);
      if (sub == null) continue;
      final canonical = aliasToCode[sub] ?? (_futureTagRe.hasMatch(sub) ? sub : null);
      if (canonical != null && seen.add(canonical)) {
        out.add(canonical);
      }
    }
    if (out.isEmpty) return const [];
    return List.unmodifiable(out);
  }
}
