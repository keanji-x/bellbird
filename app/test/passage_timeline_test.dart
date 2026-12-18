import 'package:flutter_test/flutter_test.dart';
import 'package:bellbird/models/passage_timeline.dart';
import 'package:bellbird/models/voice_models.dart';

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
}
