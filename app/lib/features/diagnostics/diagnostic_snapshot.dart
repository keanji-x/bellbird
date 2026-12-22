/// The report is opaque, ready to preview and copy. Only the native verdict
/// determines the localized summary. Unknown verdicts never become UI text.
enum SelfCheckVerdict {
  healthy('HEALTHY'),
  subgraphAnomaly('SUBGRAPH_ANOMALY'),
  streamBoundaryArtifact('STREAM_BOUNDARY_ARTIFACT'),
  anchorContaminated('ANCHOR_CONTAMINATED'),
  slowOrFallback('SLOW_OR_FALLBACK'),
  engineNotReady('ENGINE_NOT_READY'),
  incomplete('INCOMPLETE'),
  pcmAnomaly('PCM_ANOMALY'),
  synthesisFailed('SYNTHESIS_FAILED'),
  anchorFailed('ANCHOR_FAILED');

  const SelfCheckVerdict(this.code);
  final String code;
}

class DiagnosticSnapshot {
  const DiagnosticSnapshot(this.report, {this.verdict});

  final String report;
  final SelfCheckVerdict? verdict;

  static DiagnosticSnapshot? fromMap(Map<Object?, Object?>? data) {
    final report = data?['report'];
    if (report is! String || report.isEmpty) return null;
    final code = data?['verdict'];
    final verdict = SelfCheckVerdict.values
        .where((v) => v.code == code)
        .firstOrNull;
    return DiagnosticSnapshot(report, verdict: verdict);
  }
}

/// Only a fresh, explicit check can return an export capability.
typedef SelfCheckResult = ({DiagnosticSnapshot snapshot, String? exportId});
