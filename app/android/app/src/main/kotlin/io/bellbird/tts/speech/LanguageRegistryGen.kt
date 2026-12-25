// AUTO-GENERATED from crates/voice-models/language_registry.toml. DO NOT EDIT BY HAND.
// Regenerate with: python3 scripts/gen_language_registry.py --write
// Verify sync with: python3 scripts/gen_language_registry.py --check
package io.bellbird.tts.speech

import java.util.Locale

enum class ScriptClass { CJK, SPACED, UNSPACED_SEASIA, RTL }

data class LanguageSpec(
    val code: String,
    val defaultRegion: String,
    val iso639_3: String,
    val iso639Aliases: List<String>,
    val iso3166_3: String,
    val endonym: String,
    val scriptClass: ScriptClass,
    val sampleText: String,
) {
    val bcp47: String get() = "$code-$defaultRegion"
    val androidVoiceTag: String get() = "$iso639_3-$iso3166_3"
    val syntheticAliasId: String get() = "${code}_default"
}

object LanguageRegistryGen {
    val DEFAULT_SUPPORTED_LANGUAGES: List<String> = listOf("zh", "en")

    val ALL: List<LanguageSpec> = listOf(
        LanguageSpec("zh", "CN", "zho", listOf("cmn"), "CHN", "简体中文", ScriptClass.CJK, "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。"),
        LanguageSpec("en", "US", "eng", emptyList(), "USA", "English", ScriptClass.SPACED, "The evening breeze drifted gently across the quiet cobblestone street."),
        LanguageSpec("th", "TH", "tha", emptyList(), "THA", "ไทย", ScriptClass.UNSPACED_SEASIA, "สายลมยามเย็นพัดผ่านถนนสายเงียบสงบ แสงอาทิตย์ลับขอบฟ้าอย่างอ่อนโยน"),
        LanguageSpec("es", "ES", "spa", emptyList(), "ESP", "Español", ScriptClass.SPACED, "La brisa de la tarde cruzó suavemente la calle tranquila de piedra."),
        LanguageSpec("ja", "JP", "jpn", emptyList(), "JPN", "日本語", ScriptClass.CJK, "夕暮れの風が静かな石畳の路地を優しく通り抜けていきました。"),
        LanguageSpec("ko", "KR", "kor", emptyList(), "KOR", "한국어", ScriptClass.SPACED, "저녁 바람이 조용한 돌길 위로 부드럽게 불어 지나갔습니다."),
        LanguageSpec("de", "DE", "deu", listOf("ger"), "DEU", "Deutsch", ScriptClass.SPACED, "Die milde Abendbrise zog leise über die ruhige Kopfsteinpflasterstraße."),
        LanguageSpec("fr", "FR", "fra", listOf("fre"), "FRA", "Français", ScriptClass.SPACED, "La brise du soir glissait doucement le long de la rue pavée."),
        LanguageSpec("vi", "VN", "vie", emptyList(), "VNM", "Tiếng Việt", ScriptClass.SPACED, "Làn gió chiều nhẹ nhàng thổi qua con phố đá yên tĩnh."),
        LanguageSpec("id", "ID", "ind", listOf("in"), "IDN", "Bahasa Indonesia", ScriptClass.SPACED, "Angin sore berembus lembut menyusuri jalan batu yang tenang."),
        LanguageSpec("ar", "SA", "ara", emptyList(), "SAU", "العربية", ScriptClass.RTL, "هبّ نسيم المساء بهدوء عبر الطريق المرصوف بالحجارة الهادئ."),
        LanguageSpec("ru", "RU", "rus", emptyList(), "RUS", "Русский", ScriptClass.SPACED, "Вечерний ветер тихо пролетал над спокойной мощеной улицей."),
        LanguageSpec("pt", "BR", "por", emptyList(), "BRA", "Português", ScriptClass.SPACED, "A brisa da tarde soprou suavemente pela rua silenciosa de pedra."),
        LanguageSpec("it", "IT", "ita", emptyList(), "ITA", "Italiano", ScriptClass.SPACED, "La brezza della sera scivolava leggera lungo la via silenziosa."),
        LanguageSpec("tr", "TR", "tur", emptyList(), "TUR", "Türkçe", ScriptClass.SPACED, "Akşam rüzgarı sessiz taş sokağın üzerinden usulca geçti."),
        LanguageSpec("pl", "PL", "pol", emptyList(), "POL", "Polski", ScriptClass.SPACED, "Wieczorny wiatr delikatnie przepływał cichą brukowaną ulicą."),
        LanguageSpec("nl", "NL", "nld", listOf("dut"), "NLD", "Nederlands", ScriptClass.SPACED, "De avondbries waaide zachtjes door de stille geplaveide straat."),
        LanguageSpec("hi", "IN", "hin", emptyList(), "IND", "हिन्दी", ScriptClass.SPACED, "शाम की हल्की हवा शांत पत्थरों वाली गली से धीरे-धीरे गुज़र गई।"),
        LanguageSpec("ms", "MY", "msa", listOf("may"), "MYS", "Bahasa Melayu", ScriptClass.SPACED, "Bayu petang bertiup lembut menyusuri lorong batu yang sunyi."),
        LanguageSpec("tl", "PH", "tgl", listOf("fil"), "PHL", "Tagalog", ScriptClass.SPACED, "Marahang umihip ang hangin ng gabi sa tahimik na kalsadang bato."),
        LanguageSpec("sv", "SE", "swe", emptyList(), "SWE", "Svenska", ScriptClass.SPACED, "Kvällsbrisen svepte stilla över den tysta kullerstensgatan."),
        LanguageSpec("da", "DK", "dan", emptyList(), "DNK", "Dansk", ScriptClass.SPACED, "Aftenbrisen gled stille hen over den rolige brostensgade."),
        LanguageSpec("fi", "FI", "fin", emptyList(), "FIN", "Suomi", ScriptClass.SPACED, "Iltatuuli kulki lempeästi hiljaisen mukulakivikadun halki."),
        LanguageSpec("no", "NO", "nor", listOf("nb", "nn", "nob", "nno"), "NOR", "Norsk", ScriptClass.SPACED, "Kveldsbrisen strøk stille gjennom den rolige brosteinsgaten."),
        LanguageSpec("el", "GR", "ell", listOf("gre"), "GRC", "Ελληνικά", ScriptClass.SPACED, "Το απογευματινό αεράκι πέρασε απαλά από το ήσυχο πλακόστρωτο δρομάκι."),
        LanguageSpec("he", "IL", "heb", listOf("iw"), "ISR", "עברית", ScriptClass.RTL, "רוח הערב חלפה ברכות לאורך הרחוב השקט והמרוצף באבן."),
        LanguageSpec("sw", "KE", "swa", emptyList(), "KEN", "Kiswahili", ScriptClass.SPACED, "Upepo wa jioni ulipita kwa upole katika barabara tulivu ya mawe."),
        LanguageSpec("my", "MM", "mya", listOf("bur"), "MMR", "မြန်မာ", ScriptClass.UNSPACED_SEASIA, "ညနေခင်းလေပြည်သည် တိတ်ဆိတ်သော ကျောက်ခင်းလမ်းပေါ်သို့ ညင်သာစွာ တိုက်ခတ်နေသည်။"),
        LanguageSpec("km", "KH", "khm", emptyList(), "KHM", "ខ្មែរ", ScriptClass.UNSPACED_SEASIA, "ខ្យល់ល្ងាចបក់កាត់ផ្លូវថ្មដ៏ស្ងប់ស្ងាត់យ៉ាងស្រាលស្រទន់។"),
        LanguageSpec("lo", "LA", "lao", emptyList(), "LAO", "ລາວ", ScriptClass.UNSPACED_SEASIA, "ສາຍລົມຍາມແລງພັດຜ່ານຖະໜົນຫີນທີ່ງຽບສະຫງົບຢ່າງອ່ອນໂຍນ."),
    )

    private val BY_CODE: Map<String, LanguageSpec> = ALL.associateBy { it.code }
    private val BY_TAG: Map<String, LanguageSpec> = buildMap {
        for (spec in ALL) {
            put(spec.code, spec)
            put(spec.iso639_3, spec)
            for (alias in spec.iso639Aliases) put(alias, spec)
        }
    }
    private val BY_ALIAS_ID: Map<String, LanguageSpec> = ALL.associateBy { it.syntheticAliasId }

    fun primarySubtag(tag: String?): String? {
        val norm = tag?.trim()?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() } ?: return null
        val sep = norm.indexOfAny(charArrayOf('-', '_'))
        return if (sep >= 0) norm.substring(0, sep) else norm
    }

    fun lookupByCode(code: String): LanguageSpec? = BY_CODE[code.trim().lowercase(Locale.ROOT)]
    fun lookupByTag(tag: String?): LanguageSpec? = primarySubtag(tag)?.let(BY_TAG::get)
    fun canonicalCode(tag: String?): String? = lookupByTag(tag)?.code
    fun languageByAliasId(aliasId: String?): LanguageSpec? = aliasId?.trim()?.lowercase(Locale.ROOT)?.let(BY_ALIAS_ID::get)
    fun syntheticAliasIdFor(code: String): String? = BY_CODE[code.trim().lowercase(Locale.ROOT)]?.syntheticAliasId
    fun androidVoiceTagFor(code: String): String? = BY_CODE[code.trim().lowercase(Locale.ROOT)]?.androidVoiceTag
    fun allSyntheticAliasIds(): Set<String> = BY_ALIAS_ID.keys

    fun normalizeSupportedLanguages(raw: Iterable<String>): List<String> {
        val out = linkedSetOf<String>()
        for (item in raw) canonicalCode(item)?.let(out::add)
        return if (out.isEmpty()) DEFAULT_SUPPORTED_LANGUAGES else out.toList()
    }

    private val FUTURE_TAG_RE = Regex("^[a-z]{2,3}$")

    fun normalizeRuntimeLanguageCodes(raw: Iterable<String>): List<String> {
        val out = linkedSetOf<String>()
        for (item in raw) {
            val sub = primarySubtag(item) ?: continue
            val canonical = BY_TAG[sub]?.code ?: if (FUTURE_TAG_RE.matches(sub)) sub else null
            if (canonical != null) out.add(canonical)
        }
        return out.toList()
    }

    fun sampleTextFor(tag: String?): String =
        (lookupByTag(tag) ?: BY_CODE.getValue("zh")).sampleText
}
