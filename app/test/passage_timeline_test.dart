import 'package:flutter_test/flutter_test.dart';
import 'package:bellbird/features/tts_reading/passage_timeline.dart';
import 'package:bellbird/core/platform/voice_models.dart';

void main() {
  test('Autumn opening flows across two lines without shifting seeks', () {
    final sample = SamplePassage.curatedPassages.first;
    final timeline = PassageTimeline(sample);
    expect(timeline.text, startsWith('窗外的银杏叶又落了一层，十月的风吹过老屋的窗台\n'));
    for (var i = 0; i < sample.lines.length; i++) {
      final offset = (timeline.startOf(i) * timeline.text.length).floor();
      expect(timeline.text.substring(offset), startsWith(sample.lines[i]));
    }
    expect(SamplePassage.custom('一行\n二行').fullText, '一行\n二行');
  });

  final passage = SamplePassage.custom('🌙\n听见风声\nOne more line');
  final timeline = PassageTimeline(passage);

  test('Line starts round trip through the native UTF-16 substring offset', () {
    for (var i = 0; i < passage.lines.length; i++) {
      final progress = timeline.startOf(i);
      final offset = (timeline.text.length * progress).floor();
      expect(timeline.text.substring(offset), startsWith(passage.lines[i]));
      expect(timeline.lineAt(progress), i);
    }
    expect(timeline.lineAt(2 / timeline.text.length), 0);
    expect(timeline.lineAt(1), timeline.lastLine);
  });

  test('Scrubbing gives short and long lines the same share of the scale', () {
    expect(timeline.lineAtSlider(0.5), 1);
    expect(timeline.seekAtSlider(0.5), timeline.startOf(1));
    expect(timeline.sliderAt(1, timeline.startOf(1)), 0.5);
    expect(timeline.seekAtSlider(1), timeline.startOf(2));
  });

  test('Single-line passages preserve fractional seeks and progress', () {
    final single = PassageTimeline(SamplePassage.custom('Just one line'));
    expect(single.lineAtSlider(0.75), 0);
    expect(single.seekAtSlider(0.75), 0.75);
    expect(single.sliderAt(0, 0.75), 0.75);
  });

  test('Wrapped custom Chinese paragraph emits zero fake newlines and keeps seeks exact', () {
    const raw = '清晨的薄雾还未散去，街角很安静。风从巷口吹过。灯笼轻轻晃动。';
    final wrapped = SamplePassage.custom(raw);
    expect(wrapped.lines.length, greaterThan(1));
    expect(wrapped.fullText, raw);
    expect(wrapped.fullText.contains('\n'), isFalse);

    final tl = PassageTimeline(wrapped);
    for (var i = 0; i < wrapped.lines.length; i++) {
      final p = tl.startOf(i);
      final offset = (tl.text.length * p).floor();
      expect(tl.text.substring(offset), startsWith(wrapped.lines[i]));
      expect(tl.lineAt(p), i);
    }
  });

  test('Wrapped custom English paragraph preserves spaces without fake newlines', () {
    const raw =
        'Across the quiet harbor at dawn, the first morning light touched the sails.';
    final wrapped = SamplePassage.custom(raw);
    expect(wrapped.lines.length, greaterThan(1));
    expect(wrapped.fullText, raw);
    expect(wrapped.fullText.contains('\n'), isFalse);

    final tl = PassageTimeline(wrapped);
    for (var i = 0; i < wrapped.lines.length; i++) {
      final p = tl.startOf(i);
      final offset = (tl.text.length * p).floor();
      expect(tl.text.substring(offset), startsWith(wrapped.lines[i]));
      expect(tl.lineAt(p), i);
    }
  });

  test('Mixed real newlines and wrapped paragraphs preserve exact boundaries', () {
    const raw = '清晨的薄雾还未散去，街角很安静。风从巷口吹过。灯笼轻轻晃动。\n下一段开始了。';
    final wrapped = SamplePassage.custom(raw);
    expect(wrapped.fullText, raw);
    expect('\n'.allMatches(wrapped.fullText).length, 1);

    final tl = PassageTimeline(wrapped);
    for (var i = 0; i < wrapped.lines.length; i++) {
      final p = tl.startOf(i);
      final offset = (tl.text.length * p).floor();
      expect(tl.text.substring(offset), startsWith(wrapped.lines[i]));
      expect(tl.lineAt(p), i);
    }
  });

  test('Blank-line paragraph breaks stay preserved as double newlines with exact seeks', () {
    final para = SamplePassage.custom('甲\n\n乙');
    expect(para.fullText, '甲\n\n乙');
    expect(para.lines, ['甲', '乙']);
    final tl = PassageTimeline(para);
    for (var i = 0; i < para.lines.length; i++) {
      final p = tl.startOf(i);
      final offset = (tl.text.length * p).floor();
      expect(tl.text.substring(offset), startsWith(para.lines[i]));
      expect(tl.lineAt(p), i);
    }

    final wsBlank = SamplePassage.custom('第一段\n   \n\n第二段');
    expect(wsBlank.fullText, '第一段\n\n第二段');
    final wsTl = PassageTimeline(wsBlank);
    final secondOffset = (wsTl.text.length * wsTl.startOf(1)).floor();
    expect(wsTl.text.substring(secondOffset), startsWith('第二段'));
    expect(wsTl.lineAt(wsTl.startOf(1)), 1);
  });
}
