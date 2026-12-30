use super::*;

#[test]
fn preserves_prose_and_lyrics() {
    assert!(split_sentences(" \r\n ").is_empty());
    assert_eq!(split_sentences("山风\r\n明月"), ["山风，明月。"]);
    assert_eq!(split_sentences("abc\ndef"), ["abc def"]);
    assert_eq!(
        split_sentences("夜色如墨，风穿过青石长街。远处的灯笼在雨雾里轻轻摇晃！"),
        ["夜色如墨，风穿过青石长街。", "远处的灯笼在雨雾里轻轻摇晃！"]
    );
    assert_eq!(
        split_sentences(&"山".repeat(65)),
        ["山".repeat(64), "山。".into()]
    );
}

#[test]
fn keeps_closing_quotes() {
    assert_eq!(
        split_sentences("“老板，最后一班车几点开？！”少年问。"),
        ["“老板，最后一班车几点开？！”", "少年问。"]
    );
}

#[test]
fn protects_decimals_versions_and_identifiers() {
    let exact = format!("{}3.14。", "甲".repeat(60));
    assert_eq!(split_sentences(&exact), [exact]);
    for token in ["3.1415", "v1.2.3", "Node.js", "main.rs"] {
        let text = format!("{}{}，再见。", "甲".repeat(62), token);
        let parts = split_sentences(&text);
        assert!(parts.iter().any(|s| s.contains(token)), "{parts:?}");
    }
}

#[test]
fn strips_web_urls_for_audiobooks() {
    assert_eq!(
        split_sentences("请记住本书首发域名：https://www.biquge.com/book/123.html，感谢支持。"),
        ["请记住本书首发域名，感谢支持。"]
    );
    assert_eq!(
        split_sentences("详情见 www.example.com/path。下一句。"),
        ["详情见。下一句。"]
    );
    assert_eq!(
        split_sentences("这是一段足够长的正文，详情见 www.example.com/path。下一句。"),
        ["这是一段足够长的正文，详情见。", "下一句。"]
    );
    assert_eq!(
        split_sentences("请访问a.example.net继续阅读。"),
        ["请访问继续阅读。"]
    );
    assert_eq!(
        split_sentences("Read more at https://example.org/v2.3?q=1.2&k=4 now."),
        ["Read more at now."]
    );
    // Parenthesized Wikipedia URL handled cleanly by `linkify`.
    assert_eq!(
        split_sentences("参见(https://en.wikipedia.org/wiki/Link_(The_Legend_of_Zelda))正文。"),
        ["参见正文。"]
    );
    // Pure URL input yields nothing to speak.
    assert!(split_sentences("https://example.org/book/999").is_empty());
}

#[test]
fn spoken_forms_and_fullwidth_digits() {
    assert_eq!(
        split_sentences("今天是2026年12月12日，上午8点05分。"),
        ["今天是二零二六年十二月十二日，上午八点零五分。"]
    );
    assert_eq!(
        split_sentences("第1010章，08:00气温：-3.05℃。"),
        ["第一千零一十章，八点整气温：零下三点零五摄氏度。"]
    );
    assert_eq!(
        split_sentences("时间：23:59，气温36.5°C。"),
        ["时间：二十三点五十九分，气温三十六点五摄氏度。"]
    );
    assert_eq!(
        split_sentences("切到1.5倍速，再听第12章的第3段。"),
        ["切到1.5倍速，再听第十二章的第3段。"]
    );
    assert_eq!(
        split_sentences("成功率达到98.5%，同比下降-5.2％，误差0%。"),
        ["成功率达到百分之九十八点五，同比下降负百分之五点二，误差百分之零。"]
    );
    // Fullwidth digits/letters normalized before TN.
    assert_eq!(
        split_sentences("第１２章：２０２６年１２月１２日，温度－３．５℃，成功率１００％。"),
        ["第十二章：二零二六年十二月十二日，温度零下三点五摄氏度，成功率百分之一百。"]
    );
    assert_eq!(split_sentences("ＡＢＣ１２３"), ["ABC123"]);
}

#[test]
fn ambiguous_and_invalid_numbers() {
    for text in [
        "2023年2月29日。",
        "1900年2月29日。",
        "时间25:99。",
        "比分12:15。",
        "时间12:30:45。",
        "B2层A区007。",
        "At 08:05.",
        "50% off today.",
        "第12345章。",
    ] {
        assert_eq!(split_sentences(text), [text]);
    }
}

#[test]
fn strips_emoji_clusters_and_preserves_ideographs_and_ascii() {
    assert_eq!(split_sentences("甲🌙乙"), ["甲乙。"]);
    assert_eq!(split_sentences("甲𠮷乙"), ["甲𠮷乙。"]);
    assert_eq!(split_sentences("12🌙34"), ["12 34"]);
    assert_eq!(split_sentences("one🙂two"), ["one two"]);
    assert_eq!(
        split_sentences("👨‍👩‍👧‍👦一家人👍🏽太棒了🇨🇳🏴󠁧󠁢󠁥󠁮󠁧󠁿❤️‍🔥！"),
        ["一家人太棒了！"]
    );
    // Keycap emoji stripped, plain digits/#/* preserved.
    assert_eq!(split_sentences("1️⃣第一条，#1和2*3保留。"), ["第一条，#1和2*3保留。"]);
    // Explicit text presentation preserved.
    assert_eq!(split_sentences("版权©2026保留。"), ["版权©2026保留。"]);
    // Emoji-only input produces no sentences.
    assert!(split_sentences("😀🎉🔥👨‍👩‍👧‍👦🇨🇳1️⃣").is_empty());
}

#[test]
fn strips_invisible_control_and_decorative_symbols() {
    let dirty = "\u{FEFF}你\u{200B}好\u{00AD}世\u{200C}界\u{2060}！\u{0007}";
    assert_eq!(split_sentences(dirty), ["你好世界！"]);

    // Translated foreign names with middle dot must stay intact.
    assert_eq!(
        split_sentences("哈利·波特和阿加莎·克里斯蒂。"),
        ["哈利·波特和阿加莎·克里斯蒂。"]
    );

    // Decorative separator lines and ornamental shapes dropped without fusing paragraphs.
    let novel = "第一章 初遇\n\n========\n\n✦✧夜色如墨✦✧\n\n┌────┐\n雨下了一整夜。";
    assert_eq!(
        split_sentences(novel),
        ["第一章，初遇。", "夜色如墨。", "雨下了一整夜。"]
    );

    // Inline repeated decorative runs stripped.
    assert_eq!(split_sentences("前方高能~~~~注意。"), ["前方高能注意。"]);
    assert_eq!(split_sentences("重点提示====看这里。"), ["重点提示看这里。"]);
}

#[test]
fn normalizes_spaces_and_newlines_for_audiobooks() {
    // Fullwidth paragraph indent & OCR CJK inter-character spaces removed; English spaces kept.
    assert_eq!(
        split_sentences("　　夜 色 如 墨 ， 风 穿 过 青 石 长 街 。"),
        ["夜色如墨，风穿过青石长街。"]
    );
    assert_eq!(
        split_sentences("使用  Rust  和  Python   开发。"),
        ["使用 Rust 和 Python 开发。"]
    );
    assert_eq!(split_sentences("hello   \t  world"), ["hello world"]);

    // Blank line splits short titles/paragraphs even below 10 chars.
    assert_eq!(
        split_sentences("序幕\n\n雨下了一整夜。"),
        ["序幕。", "雨下了一整夜。"]
    );
    // Whitespace-only blank line also splits paragraphs.
    assert_eq!(
        split_sentences("序幕\n   \u{3000} \n雨下了一整夜。"),
        ["序幕。", "雨下了一整夜。"]
    );
    // Short dialogue lines do not get over-chopped into 2-char utterances (< 10 chars).
    assert_eq!(
        split_sentences("“你去吗？”\n“去。”\n他转身离去。"),
        ["“你去吗？”“去。”", "他转身离去。"]
    );
    // Long fixed-width TXT hard wrap (>= 28 chars, unpunctuated) glues cleanly without a phantom comma.
    let hard_wrap = "他缓缓走到老宅门前的青石板路上停下脚步抬头望着天空飘落的细\n雨，轻轻叹了一口气。";
    assert_eq!(
        split_sentences(hard_wrap),
        ["他缓缓走到老宅门前的青石板路上停下脚步抬头望着天空飘落的细雨，轻轻叹了一口气。"]
    );
    // Em-dash before newline downgrades smoothly without a double comma.
    assert_eq!(split_sentences("他说——\n你先走。"), ["他说，你先走。"]);
    // NFC canonical composition (decomposed `e + U+0301` -> `é`) & Unicode line/paragraph separators.
    assert_eq!(
        split_sentences("Cafe\u{0301}\u{2028}第一行\u{2029}\u{2029}第二段。"),
        ["Café，第一行。", "第二段。"]
    );
}

#[test]
fn folds_repeated_punctuation_and_drops_unpronounceable_chunks() {
    assert_eq!(split_sentences("太厉害了！！！！！"), ["太厉害了！"]);
    assert_eq!(split_sentences("真的吗？？？？？"), ["真的吗？"]);
    assert_eq!(split_sentences("你疯了？！？！"), ["你疯了？！"]);
    assert_eq!(split_sentences("怎么可能！？！？"), ["怎么可能！？"]);
    // 4-tier pause normalization: ellipsis / em-dash / tilde downgraded cleanly in Chinese.
    assert_eq!(split_sentences("这……怎么可能。。。。"), ["这，怎么可能。"]);
    assert_eq!(split_sentences("等一下......马上来。"), ["等一下，马上来。"]);
    assert_eq!(split_sentences("————————他走了。"), ["他走了。"]);
    assert_eq!(split_sentences("这把剑——名为青霜。"), ["这把剑，名为青霜。"]);
    assert_eq!(split_sentences("“你竟敢——”"), ["“你竟敢。”"]);
    assert_eq!(split_sentences("讨厌啦～～快过来～"), ["讨厌啦，快过来。"]);
    assert_eq!(split_sentences("大约3~5天，长10～20米。"), ["大约3到5天，长10到20米。"]);
    // Lenticular web-novel brackets unwrapped smoothly.
    assert_eq!(split_sentences("【系统提示】任务完成。"), ["系统提示，任务完成。"]);
    assert_eq!(split_sentences("耳边响起【叮】的一声。"), ["耳边响起叮的一声。"]);
    // English ellipsis stays idiomatic.
    assert_eq!(split_sentences("Wait... really???"), ["Wait... really?"]);

    // Empty paired shells stripped, real content inside brackets kept.
    assert_eq!(split_sentences("他笑了（）转身离去。"), ["他笑了转身离去。"]);
    assert_eq!(split_sentences("他笑了（轻笑）转身离去。"), ["他笑了（轻笑）转身离去。"]);
    assert_eq!(split_sentences("“”【】（）正文开始。"), ["正文开始。"]);

    // Pure punctuation / symbols never reach TTS.
    for noise in ["……", "——", "！！！", "【】", "***", "====", "，。！？", "（）"] {
        assert!(split_sentences(noise).is_empty(), "expected empty for {noise:?}");
    }
}

#[test]
fn unwraps_markdown_conservatively() {
    let md = "# 第12章 归途\n\n> 他轻声说：“**一定要回来**，看看[这封旧信](https://example.com/letter)。”\n- 记住 `Rust` 和 ~~旧梦~~\n![插图](https://example.com/pic.png)\n算式2 * 3 * 4与变量foo__bar保持原样。";
    assert_eq!(
        split_sentences(md),
        [
            "第十二章，归途。",
            "他轻声说：“一定要回来，看看这封旧信。”",
            "记住 Rust 和旧梦。",
            "算式2 * 3 * 4与变量foo__bar保持原样。",
        ]
    );
}

#[test]
fn original_byte_ranges_survive_expansion_and_cleaning() {
    let first = " 🏔“日期是2000年02月29日。”";
    let second = "第12节";
    let input = format!("{first}{second}");
    let parts = split_with_ranges(&input);
    assert_eq!(parts.len(), 2);
    assert_eq!(&input[parts[0].source.clone()], first);
    assert_eq!(&input[parts[1].source.clone()], second);
    assert_eq!(parts[0].spoken, "“日期是二零零零年二月二十九日。”");
    assert_eq!(parts[1].spoken, "第十二节。");

    // Verify invariants across messy audiobook input with dropped sections.
    let messy = "====\n\n　　第一章 初遇😀\n\n😀😀\n\n“你来了？”\n“嗯。”\nhttps://example.com";
    let parts = split_with_ranges(messy);
    assert_eq!(
        parts.iter().map(|s| s.spoken.as_str()).collect::<Vec<_>>(),
        ["第一章，初遇。", "“你来了？”“嗯。”"]
    );
    let mut prev_end = 0usize;
    for s in &parts {
        assert!(messy.is_char_boundary(s.source.start));
        assert!(messy.is_char_boundary(s.source.end));
        assert!(s.source.start >= prev_end);
        assert!(s.source.start <= s.source.end);
        assert!(s.source.end <= messy.len());
        prev_end = s.source.end;
    }
}

#[test]
fn review_regressions_p1_and_p2() {
    // P1-1: malformed `![1]` followed later by `[Map](map.png)` must never delete prose between them;
    // numeric annotations such as `[评分](9.75)` must never be mistaken for relative link targets.
    assert_eq!(
        split_sentences("Stop![1] He ran away. [Map](map.png)"),
        ["Stop![1] He ran away.", "Map"]
    );
    assert_eq!(
        split_sentences("前文[1]正常内容不能丢，后面还有[参考](https://example.com)。"),
        ["前文[1]正常内容不能丢，后面还有参考。"]
    );
    assert_eq!(split_sentences("[评分](9.75)"), ["[评分](9.75)"]);
    assert_eq!(split_sentences("[体温](37.25)"), ["[体温](37.25)"]);
    assert_eq!(split_sentences("[版本](1.23)"), ["[版本](1.23)"]);

    // P1-2: Unicode Letter_Number / Other_Number (`①`, `Ⅲ`) are speakable; keycaps are empty.
    assert_eq!(split_sentences("①"), ["①"]);
    assert_eq!(split_sentences("Ⅲ"), ["Ⅲ"]);
    assert!(split_sentences("1️⃣ 2⃣ #️⃣ *️⃣").is_empty());

    // P1-4: numeric ranges with temperature / percentage units when Chinese context is present.
    // Pure non-Chinese standalone temperature strings remain untouched so Thai/EN/ES/JA are never
    // rewritten into Chinese prose.
    assert_eq!(split_sentences("温度10～20℃。"), ["温度十到二十摄氏度。"]);
    assert_eq!(split_sentences("温度-5～10℃。"), ["温度零下五到十摄氏度。"]);
    assert_eq!(split_sentences("温度10℃～20℃。"), ["温度十摄氏度到二十摄氏度。"]);
    assert_eq!(split_sentences("10～20℃"), ["10~20℃"]);
    assert_eq!(split_sentences("10℃～20℃"), ["10℃~20℃"]);
    assert_eq!(split_sentences("10 ～ 20℃"), ["10~20℃"]);
    assert_eq!(split_sentences("增长10%～20%。"), ["增长百分之十到百分之二十。"]);
    assert_eq!(split_sentences("增长10～20%。"), ["增长百分之十到百分之二十。"]);
    assert_eq!(split_sentences("增长10% ～ 20%。"), ["增长百分之十到百分之二十。"]);

    // P1-5: atomic punctuation runs never split mid-ellipsis across offsets 8, 10, 42, 64.
    assert_eq!(
        split_sentences("He paused... then left."),
        ["He paused... then left."]
    );
    for prefix_len in [8usize, 10, 42, 64] {
        let input = format!("{}......继续走。", "甲".repeat(prefix_len));
        let parts = split_sentences(&input);
        assert!(
            parts.iter().all(|p| !p.starts_with('.')),
            "ellipsis split at prefix_len={prefix_len}: {parts:?}"
        );
        let joined: String = parts.concat();
        assert!(joined.contains("继续走。"), "lost tail at prefix_len={prefix_len}: {parts:?}");
    }

    // P1-6: symmetric ASCII quotes never merge adjacent dialogue utterances.
    assert_eq!(split_sentences("\"Go\" \"Now\""), ["\"Go\" \"Now\""]);
    assert_eq!(split_sentences("'Yes' 'No'"), ["'Yes' 'No'"]);

    // P2: technical acronyms & English titles preserved; long CN chapter numerals; invisible gap.
    assert_eq!(
        split_sentences("I asked Dr. Smith about ASP.NET and VB.NET."),
        ["I asked Dr. Smith about ASP.NET and VB.NET."]
    );
    assert_eq!(
        split_sentences("第一千二百三十四章 初遇"),
        ["第一千二百三十四章，初遇。"]
    );
    assert_eq!(split_sentences("12\u{200B}34"), ["12 34"]);
}

#[test]
fn malformed_markup_and_long_inputs_preserve_invariants() {
    let long_spaces = format!("{}正文。", " ".repeat(2000));
    let long_brackets = format!("{}[ok](https://example.com)", "[".repeat(1000));
    let long_combining = format!("a{}b", "\u{0301}".repeat(500));
    let long_stars = format!("{}结尾。", "**".repeat(500));
    let cases = [
        long_spaces.as_str(),
        long_brackets.as_str(),
        long_combining.as_str(),
        long_stars.as_str(),
        "![broken[nest](x) 保留正文。\n\n【未闭合正文",
        "👨‍👩‍👧‍👦\u{FE0F}\u{200D}\u{00AD}\u{202E}测试\u{2028}继续",
    ];
    for input in cases {
        let parts = split_with_ranges(input);
        let mut prev_end = 0usize;
        for s in &parts {
            assert!(input.is_char_boundary(s.source.start));
            assert!(input.is_char_boundary(s.source.end));
            assert!(s.source.start >= prev_end);
            assert!(s.source.start <= s.source.end);
            assert!(s.source.end <= input.len());
            assert!(!s.spoken.is_empty());
            prev_end = s.source.end;
        }
    }
}

#[test]
fn cross_sentence_packing_and_typed_break_kinds() {
    // 1. Chunk 0 stays short for fast TTFA; Chunk 1..N packs consecutive short declarative
    //    sentences within [PACK_MIN_CHARS, PACK_SOFT_MAX_CHARS] (32..=48 chars).
    let narration = "清晨的薄雾还未散去，街角很安静。风从巷口吹过。灯笼轻轻晃动。石板路泛着微光。远处传来几声犬吠。";
    let parts = split_with_ranges(narration);
    assert_eq!(
        parts.iter().map(|s| s.spoken.as_str()).collect::<Vec<_>>(),
        [
            "清晨的薄雾还未散去，街角很安静。",
            "风从巷口吹过。灯笼轻轻晃动。石板路泛着微光。远处传来几声犬吠。",
        ]
    );
    assert_eq!(parts[0].break_after, BreakKind::Sentence);
    assert_eq!(parts[1].break_after, BreakKind::End);

    // Alignment trace stays 100% reliable across packed breath groups.
    let plan = plan_alignment_for_spoken(narration, 0, false);
    assert!(plan.reliable);
    assert!(!plan.atoms().is_empty());

    // 2. Never packs across blank-line paragraph breaks, dialogue-turn newlines, or expressive
    //    terminators (`！`/`？`, >= 10 chars), and emits typed BreakKind pauses in strict order.
    let scene = "夜色如墨，老城安静下来。\n\n“你今天去哪儿了？”\n“我去了一趟青石老街。”\n他忍不住轻轻叹了口气！接着转身离开。";
    let scene_parts = split_with_ranges(scene);
    assert_eq!(
        scene_parts.iter().map(|s| s.spoken.as_str()).collect::<Vec<_>>(),
        [
            "夜色如墨，老城安静下来。",
            "“你今天去哪儿了？”",
            "“我去了一趟青石老街。”",
            "他忍不住轻轻叹了口气！",
            "接着转身离开。",
        ]
    );
    assert_eq!(scene_parts[0].break_after, BreakKind::Paragraph);
    assert_eq!(scene_parts[1].break_after, BreakKind::DialogueTurn);
    assert_eq!(scene_parts[2].break_after, BreakKind::DialogueTurn);
    assert_eq!(scene_parts[3].break_after, BreakKind::Expressive);
    assert_eq!(scene_parts[4].break_after, BreakKind::End);

    // 3. Raised comma-split threshold (52 chars): a 46-char sentence stays whole instead of
    //    splitting mid-clause at 42, while a 55-char sentence splits with BreakKind::Clause.
    let mid_46 = format!("{}，后面继续说。", "甲".repeat(43));
    let mid_46_parts = split_with_ranges(&mid_46);
    assert_eq!(mid_46_parts.len(), 1);
    assert_eq!(mid_46_parts[0].break_after, BreakKind::End);

    let long_comma = format!("{}，后面还有一整句需要说完。", "甲".repeat(52));
    let long_comma_parts = split_with_ranges(&long_comma);
    assert_eq!(long_comma_parts.len(), 2);
    assert_eq!(long_comma_parts[0].break_after, BreakKind::Clause);
    assert_eq!(long_comma_parts[1].break_after, BreakKind::End);

    // 4. Pause duration hierarchy is strictly ordered and End is 0 ms.
    assert_eq!(BreakKind::End.default_pause_ms(), 0);
    assert!(BreakKind::End.default_pause_ms() < BreakKind::Clause.default_pause_ms());
    assert!(BreakKind::Clause.default_pause_ms() < BreakKind::Sentence.default_pause_ms());
    assert!(BreakKind::Sentence.default_pause_ms() < BreakKind::Expressive.default_pause_ms());
    assert!(BreakKind::Expressive.default_pause_ms() < BreakKind::DialogueTurn.default_pause_ms());
    assert!(BreakKind::DialogueTurn.default_pause_ms() < BreakKind::Paragraph.default_pause_ms());

    // 5. Lookahead honors protected titles (`Dr.`) and numeric decimals (`36.5℃`) so packing
    //    never overshoots into mid-word HARD_MAX_CHARS cuts or breaks voice-align reliability.
    let en = "First chunk here. Second chunk here. Dr. Smith walked down the very long hall quickly.";
    let en_parts = split_with_ranges(en);
    assert_eq!(
        en_parts.iter().map(|s| s.spoken.as_str()).collect::<Vec<_>>(),
        [
            "First chunk here.",
            "Second chunk here.",
            "Dr. Smith walked down the very long hall quickly.",
        ]
    );
    assert!(plan_alignment_for_spoken(en, 0, false).reliable);

    let cn_temp = "清晨的薄雾还未散去，街角很安静。今天室外阳光真的非常刺眼。实测温度已经达到36.5℃并且持续上升导致整条街道热浪滚滚让人实在难以忍受。";
    let cn_temp_parts = split_with_ranges(cn_temp);
    assert_eq!(cn_temp_parts.len(), 3);
    assert_eq!(cn_temp_parts[1].spoken, "今天室外阳光真的非常刺眼。");
    assert!(plan_alignment_for_spoken(cn_temp, 0, false).reliable);

    // 6. Exact 64-char sentences, closing-punct terminators, and 64-char dialogue turns keep
    //    their semantic BreakKind instead of downgrading to BreakKind::Clause.
    let exact_exclam = format!("{}！下一句。", "甲".repeat(63));
    let exact_exclam_parts = split_with_ranges(&exact_exclam);
    assert_eq!(exact_exclam_parts.len(), 2);
    assert_eq!(exact_exclam_parts[0].break_after, BreakKind::Expressive);

    let exact_period = format!("{}。下一句。", "甲".repeat(64));
    let exact_period_parts = split_with_ranges(&exact_period);
    assert_eq!(exact_period_parts.len(), 2);
    assert_eq!(exact_period_parts[0].break_after, BreakKind::Sentence);

    let exact_dial = format!("“{}”\n“下一句说话。”", "甲".repeat(61));
    let exact_dial_parts = split_with_ranges(&exact_dial);
    assert_eq!(exact_dial_parts.len(), 2);
    assert_eq!(exact_dial_parts[0].break_after, BreakKind::DialogueTurn);

    // 7. Blank line after non-speakable noise still upgrades the preceding spoken chunk to Paragraph.
    let noise_para = "第一句足够十个字。\n……\n\n下一段正文。";
    let noise_para_parts = split_with_ranges(noise_para);
    assert_eq!(noise_para_parts.len(), 2);
    assert_eq!(noise_para_parts[0].break_after, BreakKind::Paragraph);
    assert_eq!(noise_para_parts[1].break_after, BreakKind::End);
}

#[test]
fn extended_kv512_chunk_budget_packs_wider_breath_groups_with_fast_start_and_alignment() {
    assert_eq!(ChunkBudget::for_lm_max_seq(None), ChunkBudget::Standard);
    assert_eq!(ChunkBudget::for_lm_max_seq(Some(256)), ChunkBudget::Standard);
    assert_eq!(ChunkBudget::for_lm_max_seq(Some(512)), ChunkBudget::Extended);

    let autumn = "十月的风吹过老巷的银杏树，树叶一片片落进青石板的缝隙里。街角那家旧书店的灯还亮着，店主低头整理着一摞泛黄的信纸。我推开门，铃铛轻轻响了一声，空气里飘着淡淡的松木与墨水味。你在信里说，今年冬天可能会下很大的雪。";
    let std_parts = split_with_ranges_budget(autumn, ChunkBudget::Standard);
    let ext_parts = split_with_ranges_budget(autumn, ChunkBudget::Extended);

    // Chunk 0 stays fast-start on BOTH budgets (zero TTFA regression).
    assert_eq!(ext_parts[0].spoken, std_parts[0].spoken);
    // Steady-state Chunk 1 packs the remaining ~75 chars into a single breath group under Extended.
    assert!(
        ext_parts.len() < std_parts.len(),
        "expected Extended budget to pack fewer chunks: std={} ext={}",
        std_parts.len(),
        ext_parts.len()
    );
    assert_eq!(ext_parts.len(), 2);
    assert_eq!(ext_parts[0].break_after, BreakKind::Sentence);
    assert_eq!(ext_parts[1].break_after, BreakKind::End);

    // Alignment trace stays 100% reliable with the matching Extended budget.
    let plan = plan_alignment_for_spoken_with_budget(autumn, 0, false, ChunkBudget::Extended);
    assert!(plan.reliable);
}

#[test]
fn compact_window_preserves_whole_sentences_balanced_splits_and_no_synthetic_clause_period() {
    let compact = ChunkBudget::Window(SynthesisWindow::COMPACT);

    // 1. Short sentence (< 8 chars) before a 30-char sentence MUST stay cleanly bounded —
    //    never skip past the period to glue onto the first half of the next sentence.
    let short_then_long =
        "那是你外公啊。每逢大雾天，他就提着灯，沿着河岸走到渡口，等最后一班船回来。";
    let parts = split_with_ranges_budget(short_then_long, compact);
    assert_eq!(
        parts.iter().map(|s| s.spoken.as_str()).collect::<Vec<_>>(),
        [
            "那是你外公啊。",
            "每逢大雾天，他就提着灯，沿着河岸走到渡口，等最后一班船回来。",
        ]
    );
    assert_eq!(parts[0].break_after, BreakKind::Sentence);
    assert_eq!(parts[1].break_after, BreakKind::End);

    // 2. Oversized sentence (> 48 units) splits near the midpoint at highest-priority boundary,
    //    marking internal cut as BreakKind::Clause and never appending synthetic '。'.
    let long_clauses = "甲".repeat(20)
        + "，"
        + &"乙".repeat(12)
        + "，"
        + &"丙".repeat(26)
        + "。";
    let clause_parts = split_with_ranges_budget(&long_clauses, compact);
    assert_eq!(clause_parts.len(), 2);
    assert_eq!(clause_parts[0].break_after, BreakKind::Clause);
    assert_eq!(clause_parts[1].break_after, BreakKind::End);
    assert_eq!(clause_parts[0].spoken.chars().count(), 34); // 20 + '，' + 12 + '，'
    assert!(!clause_parts[0].spoken.ends_with('。'));

    // Semicolon is a natural Sentence boundary; colon strictly beats comma inside an oversized sentence.
    let semi_break = "甲".repeat(18)
        + "；"
        + &"乙".repeat(16)
        + "，"
        + &"丙".repeat(24)
        + "。";
    let semi_parts = split_with_ranges_budget(&semi_break, compact);
    assert_eq!(semi_parts.len(), 2);
    assert!(semi_parts[0].spoken.ends_with('；'));
    assert_eq!(semi_parts[0].break_after, BreakKind::Sentence);

    let colon_vs_comma = "甲".repeat(18)
        + "："
        + &"乙".repeat(16)
        + "，"
        + &"丙".repeat(24)
        + "。";
    let colon_parts = split_with_ranges_budget(&colon_vs_comma, compact);
    assert_eq!(colon_parts.len(), 2);
    assert!(colon_parts[0].spoken.ends_with('：'));
    assert_eq!(colon_parts[0].break_after, BreakKind::Clause);

    // Hard split without punctuation MUST NOT append a synthetic '。' to the Clause slice.
    let unpunctuated = "甲".repeat(52);
    let hard_parts = split_with_ranges_budget(&unpunctuated, compact);
    assert_eq!(hard_parts.len(), 2);
    assert_eq!(hard_parts[0].spoken, "甲".repeat(48));
    assert_eq!(hard_parts[0].break_after, BreakKind::Clause);
    assert_eq!(hard_parts[1].spoken, "甲甲甲甲。");
    assert_eq!(hard_parts[1].break_after, BreakKind::End);

    // 3. Chinese enumeration comma `、` acts as a graceful fallback before a hard cut.
    let enum_list = "甲".repeat(28) + "、" + &"乙".repeat(28) + "。";
    let enum_parts = split_with_ranges_budget(&enum_list, compact);
    assert_eq!(enum_parts.len(), 2);
    assert_eq!(enum_parts[0].spoken, format!("{}、", "甲".repeat(28)));
    assert_eq!(enum_parts[0].break_after, BreakKind::Clause);

    // 4. English sentences stay intact under linguistic weighting up to 48 units / 180 raw chars
    //    (avoiding mid-phrase chops on normal 14-25 word sentences), while genuinely long
    //    multi-clause sentences split cleanly at comma boundaries and raw chars remain capped <= 180.
    let en_sentence = "The quiet river curved slowly past the old stone bridge in the morning light.";
    assert!(en_sentence.len() > 72);
    let en_intact = split_with_ranges_budget(en_sentence, compact);
    assert_eq!(en_intact.len(), 1);
    assert_eq!(en_intact[0].spoken, en_sentence);
    assert!(plan_alignment_for_spoken_with_budget(en_sentence, 0, false, compact).reliable);

    let en_long_clause = "Right now, every single layer of this transformer language model, its flow matching diffusion network, and the 44 kilohertz audio decoder is executing directly on the Apple Neural Engine, with zero cloud calls and zero GPU usage.";
    assert!(en_long_clause.len() > 180);
    let en_long_split = split_with_ranges_budget(en_long_clause, compact);
    assert_eq!(en_long_split.len(), 2);
    assert_eq!(en_long_split[0].break_after, BreakKind::Clause);
    assert!(
        en_long_split[0].spoken.ends_with(','),
        "long English sentence should split on a comma, got {:?}",
        en_long_split[0].spoken
    );
    assert!(en_long_split.iter().all(|c| c.spoken.chars().count() <= 180));
    assert!(plan_alignment_for_spoken_with_budget(en_long_clause, 0, false, compact).reliable);

    let en_fit = "She walked slowly through the quiet garden after the rain.";
    let en_fit_parts = split_with_ranges_budget(en_fit, compact);
    assert_eq!(en_fit_parts.len(), 1);
    assert_eq!(en_fit_parts[0].spoken, en_fit);
    assert!(plan_alignment_for_spoken_with_budget(en_fit, 0, false, compact).reliable);

    // 5. P1 regression: Compact split at trailing `……` MUST downgrade to `，`, NEVER `。`.
    let ellipsis_split = format!("{}……{}", "甲".repeat(24), "乙".repeat(24));
    let ell_parts = split_with_ranges_budget(&ellipsis_split, compact);
    assert_eq!(ell_parts.len(), 2);
    assert_eq!(ell_parts[0].break_after, BreakKind::Clause);
    assert!(ell_parts[0].spoken.ends_with('，'), "got {:?}", ell_parts[0].spoken);
    assert!(!ell_parts[0].spoken.ends_with('。'));
    assert_eq!(ell_parts[1].break_after, BreakKind::End);

    // 6. P1 regression: inline footnote `走！[1]` followed by a long sentence (with or without
    //    commas) preserves the Expressive boundary right after `走！[1]` instead of cutting mid-sentence.
    let footnote_compact = format!("走！[1]{}", "甲".repeat(50));
    let fn_parts = split_with_ranges_budget(&footnote_compact, compact);
    assert_eq!(fn_parts[0].spoken, "走！[1]");
    assert_eq!(fn_parts[0].break_after, BreakKind::Expressive);

    let footnote_with_comma = format!("走！[1]{}，{}", "甲".repeat(25), "乙".repeat(24));
    let fn_comma_parts = split_with_ranges_budget(&footnote_with_comma, compact);
    assert_eq!(fn_comma_parts[0].spoken, "走！[1]");
    assert_eq!(fn_comma_parts[0].break_after, BreakKind::Expressive);

    let footnote_std = format!("走！[1]{}。", "甲".repeat(60));
    let fn_std_parts = split_with_ranges(&footnote_std);
    assert_eq!(fn_std_parts.len(), 2);
    assert_eq!(fn_std_parts[0].spoken, "走！[1]");
    assert_eq!(fn_std_parts[0].break_after, BreakKind::Expressive);
    assert_eq!(fn_std_parts[1].spoken, format!("{}。", "甲".repeat(60)));

    // 7. P2 regression: Linguistic mode measures expanded readings (e.g. `1%` -> `百分之一`, 4 chars)
    //    and keeps combining marks attached to their base character.
    let pct_run = format!("值{}", "1%".repeat(13)); // 27 raw chars, 53 spoken chars (`值` + `百分之一` * 13) > 48 units
    let pct_parts = split_with_ranges_budget(&pct_run, compact);
    assert_eq!(pct_parts.len(), 2);
    assert_eq!(pct_parts[0].break_after, BreakKind::Clause);

    let combining = format!("{}e\u{0301}乙", "甲".repeat(47));
    let comb_parts = split_with_ranges_budget(&combining, compact);
    assert_eq!(comb_parts.len(), 2);
    assert_eq!(comb_parts[0].spoken, "甲".repeat(47));
    assert_eq!(comb_parts[1].spoken, "é乙。");
    assert!(plan_alignment_for_spoken_with_budget(&combining, 0, false, compact).reliable);

    // 8. P2 regression: SynthesisWindow getters expose validated fields while preventing bypass.
    let w = SynthesisWindow::COMPACT;
    assert_eq!(
        (w.first_target(), w.pack_min(), w.pack_soft_max(), w.max_units(), w.max_chars(), w.weight()),
        (14, 18, 34, 48, 180, WeightMode::Linguistic)
    );
}

#[test]
fn multilingual_temperature_is_gated_on_chinese_context() {
    for text in [
        "อุณหภูมิ 36.5°C วันนี้",
        "It is 36.5°C outside.",
        "Hace 36.5°C en Madrid.",
        "今日は36.5℃です。",
        "気温は10～20℃でした。",
        "Range 10~20℃.",
    ] {
        let out = split_sentences(text).join(" ");
        assert!(
            !out.contains("摄氏度"),
            "non-Chinese temperature must not turn into Chinese for `{text}` -> `{out}`"
        );
    }
    assert_eq!(split_sentences("气温36.5°C。"), ["气温三十六点五摄氏度。"]);
    assert_eq!(split_sentences("气温10~20℃。"), ["气温十到二十摄氏度。"]);
}

#[test]
fn thai_segmentation_weights_tokens_protects_marks_and_aligns_words() {
    use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

    let spaceless_thai = "สายลมยามเย็นพัดผ่านถนนสายเงียบสงบแสงอาทิตย์ลับขอบฟ้าอย่างอ่อนโยนและเงียบสงัดมาก\
        ผู้คนต่างเดินกลับบ้านด้วยความสงบสุขและรอยยิ้มที่อบอุ่นในยามค่ำคืนอันงดงามแห่งฤดูหนาว\
        เสียงคลื่นกระทบฝั่งเบาๆเหมือนเสียงเพลงกล่อมโลกให้หลับใหลอย่างช้าๆตลอดทั้งคืน";

    let chunks = split_sentences(spaceless_thai);
    assert!(chunks.len() >= 4, "expected long Thai text to split safely: {chunks:?}");
    for chunk in &chunks {
        let units: usize = chunk.chars().map(char_budget_weight).sum();
        assert!(
            units <= SynthesisWindow::STANDARD.max_units(),
            "Thai chunk exceeded Standard unit budget ({units}): `{chunk}`"
        );
        // Never start a chunk with a combining mark or Thai repetition sign `ๆ`.
        if let Some(first) = chunk.chars().next() {
            assert_ne!(
                first.general_category_group(),
                GeneralCategoryGroup::Mark,
                "chunk started with orphaned combining mark: `{chunk}`"
            );
            assert_ne!(
                first, '\u{0E46}',
                "chunk started with orphaned repetition sign ๆ: `{chunk}`"
            );
        }
    }

    // Batch B=4 segments must also stay bounded and mark-safe.
    let batch = split_batch_segments(spaceless_thai);
    assert!(batch.len() >= 4);
    for seg in &batch {
        let units: usize = seg.chars().map(char_budget_weight).sum();
        assert!(
            units <= MAX_BATCH_SEGMENT_CHARS,
            "Thai batch segment exceeded unit cap ({units}): `{seg}`"
        );
        let first = seg.chars().next().unwrap();
        assert_ne!(first.general_category_group(), GeneralCategoryGroup::Mark);
        assert_ne!(first, '\u{0E46}');
    }

    // Alignment must segment spaceless Thai into multiple word-level atoms with reliable=true.
    let short_thai = "สายลมยามเย็นพัดผ่านถนนสายเงียบสงบแสงอาทิตย์ลับขอบฟ้า";
    let plan = plan_alignment_for_spoken(short_thai, 0, false);
    assert!(plan.reliable, "expected reliable alignment plan for Thai");
    assert!(
        plan.atoms().len() >= 4,
        "expected ICU4X word-level Thai atoms, got {} atoms",
        plan.atoms().len()
    );

    // Explicit `ๆ` repetition safety test inside a long run that triggers splitting.
    let rep_thai = format!(
        "{}มากๆ{}",
        "ดี".repeat(15),
        "สบาย".repeat(10)
    );
    for chunk in split_sentences(&rep_thai) {
        assert!(!chunk.starts_with('\u{0E46}'), "split orphaned ๆ: `{chunk}`");
    }
    for seg in split_batch_segments(&rep_thai) {
        assert!(!seg.starts_with('\u{0E46}'), "batch split orphaned ๆ: `{seg}`");
    }

    // Hard-cut boundary right before `ๆ` (31 Thai chars + `ๆ`) must NOT orphan `ๆ`.
    let exact_rep_cut = format!("{}{}", "ส".repeat(32), "\u{0E46}ดีมาก");
    for chunk in split_sentences(&exact_rep_cut) {
        assert!(!chunk.starts_with('\u{0E46}'), "hard cut orphaned ๆ: `{chunk}`");
        let units: usize = chunk.chars().map(char_budget_weight).sum();
        assert!(units <= SynthesisWindow::STANDARD.max_units(), "units={units} for `{chunk}`");
    }
    for seg in split_batch_segments(&exact_rep_cut) {
        assert!(!seg.starts_with('\u{0E46}'), "batch hard cut orphaned ๆ: `{seg}`");
        let units: usize = seg.chars().map(char_budget_weight).sum();
        assert!(units <= 64, "SE-Asian batch seg exceeded 64 units ({units}): `{seg}`");
    }

    // Thai alignment with `ๆ` and combining marks stays reliable.
    let thai_with_rep_and_marks = "เสียงคลื่นกระทบฝั่งเบาๆเหมือนเสียงเพลงกล่อมโลกให้หลับใหลอย่างช้าๆ";
    let rep_plan = plan_alignment_for_spoken(thai_with_rep_and_marks, 0, false);
    assert!(rep_plan.reliable, "expected reliable alignment for Thai with ๆ and marks");
    assert!(rep_plan.atoms().len() >= 4);

    // Pathological combining-mark run (`ก` + 100× U+0E34) must stay bounded within unit budget
    // (capped at MAX_COMBINING_MARKS_PER_BASE per token; pure-mark overflow chunks are dropped as
    // unspeakable noise so no chunk ever blows up HTP 256).
    let zalgo_thai = format!("ก{}ข", "\u{0E34}".repeat(100));
    let zalgo_chunks = split_sentences(&zalgo_thai);
    assert!(!zalgo_chunks.is_empty(), "expected base Thai chars to survive combining-mark flood");
    for chunk in &zalgo_chunks {
        let units: usize = chunk.chars().map(char_budget_weight).sum();
        assert!(
            units <= SynthesisWindow::STANDARD.max_units(),
            "combining-mark chunk blew up budget ({units} units)"
        );
    }
    assert!(zalgo_chunks[0].starts_with('ก'));
    assert!(zalgo_chunks.last().unwrap().ends_with('ข'));
}

#[test]
fn local_context_chinese_temperature_gating_handles_mixed_scripts() {
    // Mixed Chinese + Thai in the same line must NOT convert temperature to Chinese.
    let mixed_same_line = split_sentences("测试：อุณหภูมิ 36.5°C").join(" ");
    assert!(
        !mixed_same_line.contains("摄氏度"),
        "mixed Chinese+Thai line converted temp to Chinese: `{mixed_same_line}`"
    );

    // Separate sentences: pure Chinese converts, Thai sentence stays untouched.
    let separate = split_sentences("今天36.5°C。อุณหภูมิ 38.0°C").join(" ");
    assert!(separate.contains("三十六点五摄氏度"), "got `{separate}`");
    assert!(separate.contains("38.0°C"), "got `{separate}`");
    assert!(!separate.contains("三十八"), "got `{separate}`");

    // Pure Chinese without trailing period still expands normally.
    assert_eq!(split_sentences("今天36.5°C"), ["今天三十六点五摄氏度。"]);

    // Independent Chinese sentence following a Japanese kana sentence still expands its temperature.
    let jp_then_cn = split_sentences("今日は晴れ。今天36.5°C。").join(" ");
    assert!(
        jp_then_cn.contains("三十六点五摄氏度"),
        "independent Chinese sentence after Japanese kana should expand temp: `{jp_then_cn}`"
    );

    // Spaced Thai repetition sign (`ก ๆ`) at exact budget boundary must never orphan `ๆ`.
    let spaced_rep_cut = format!("{}ก ๆข", "甲".repeat(61));
    for chunk in split_sentences(&spaced_rep_cut) {
        assert!(!chunk.starts_with('\u{0E46}'), "spaced cut orphaned ๆ: `{chunk}`");
    }
    for seg in split_batch_segments(&spaced_rep_cut) {
        assert!(!seg.starts_with('\u{0E46}'), "batch spaced cut orphaned ๆ: `{seg}`");
    }

    // 4-byte supplementary scalars (e.g. CJK Extension B `U+20000`) are weighted as 3 units so
    // even a 62-char run stays safely split for HTP 256 (`<= 21` chars = 84 byte-fallback tokens).
    let ext_b = format!("{}ส", "\u{20000}".repeat(62));
    let ext_b_chunks = split_sentences(&ext_b);
    assert!(ext_b_chunks.len() >= 3, "expected 4-byte run to split: {ext_b_chunks:?}");
    for chunk in &ext_b_chunks {
        let four_byte_bytes: usize = chunk.chars().map(char::len_utf8).sum();
        assert!(
            four_byte_bytes <= 100,
            "4-byte chunk too heavy for HTP 256 ({four_byte_bytes} UTF-8 bytes)"
        );
    }
}
