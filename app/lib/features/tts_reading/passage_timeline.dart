import '../../core/platform/voice_models.dart';

/// The slider gives each line equal space. Android seeks by UTF-16 offset in
/// the newline-joined text. Cache the conversion once per selected passage.
class PassageTimeline {
  PassageTimeline(this.passage) : text = passage.fullText {
    var offset = 0;
    for (var i = 0; i < passage.lines.length; i++) {
      _starts.add(offset);
      offset += passage.lines[i].length;
      if (i < passage.lines.length - 1) {
        offset += passage.separatorAfter(i).length;
      }
    }
  }

  final SamplePassage passage;
  final String text;
  final _starts = <int>[];

  int get lastLine => _starts.length - 1;

  double startOf(int line) {
    if (line == 0) return 0;
    // Android floors length * progress. Aim halfway into the first code unit.
    return (_starts[line] + 0.5) / text.length;
  }

  int lineAt(double progress) {
    final offset = (progress * text.length).floor();
    var low = 0;
    var high = lastLine;
    while (low < high) {
      final mid = (low + high + 1) ~/ 2;
      if (_starts[mid] <= offset) {
        low = mid;
      } else {
        high = mid - 1;
      }
    }
    return low;
  }

  int lineAtSlider(double position) => (position * lastLine).round();

  double seekAtSlider(double position) =>
      lastLine == 0 ? position : startOf(lineAtSlider(position));

  double sliderAt(int line, double progress) =>
      lastLine == 0 ? progress : line / lastLine;
}
