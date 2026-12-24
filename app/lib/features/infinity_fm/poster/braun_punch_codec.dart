import 'dart:typed_data';

/// Density tier specification for the Braun perforated speaker-grille optical score.
class PunchTier {
  const PunchTier({
    required this.id,
    required this.cols,
    required this.rows,
    required this.anchorSize,
    required this.rsBlocks,
    required this.eccPerBlock,
    required this.maxPayloadBytes,
  });

  final int id;
  final int cols;
  final int rows;
  final int anchorSize;
  final int rsBlocks;
  final int eccPerBlock;
  final int maxPayloadBytes;

  int get totalCells => cols * rows - 4 * anchorSize * anchorSize;
  int get totalBytes => totalCells ~/ 8;
  int get totalEccBytes => rsBlocks * eccPerBlock;
  int get totalDataBytes => totalBytes - totalEccBytes;

  /// T0: 56×24, 3×3 corner anchors, 163B total (1 block, n=163, k=127, ecc=36), 120B net payload.
  static const PunchTier t0 = PunchTier(
    id: 0,
    cols: 56,
    rows: 24,
    anchorSize: 3,
    rsBlocks: 1,
    eccPerBlock: 36,
    maxPayloadBytes: 120,
  );

  /// T1: 72×32, 4×4 corner anchors, 280B total (2 blocks, n=140, k=108, ecc=32), 209B net payload.
  static const PunchTier t1 = PunchTier(
    id: 1,
    cols: 72,
    rows: 32,
    anchorSize: 4,
    rsBlocks: 2,
    eccPerBlock: 32,
    maxPayloadBytes: 209,
  );

  /// T2: 88×40, 5×5 corner anchors, 427B total (2 blocks, n=214/213, k=166/165, ecc=48), 324B net payload.
  static const PunchTier t2 = PunchTier(
    id: 2,
    cols: 88,
    rows: 40,
    anchorSize: 5,
    rsBlocks: 2,
    eccPerBlock: 48,
    maxPayloadBytes: 324,
  );

  static const List<PunchTier> all = [t0, t1, t2];

  static PunchTier? byId(int id) {
    if (id < 0 || id >= all.length) return null;
    return all[id];
  }

  /// True if cell `(x, y)` belongs to one of the 4 CNC corner anchor blocks.
  bool isAnchorCell(int x, int y) {
    final a = anchorSize;
    final inLeft = x < a;
    final inRight = x >= cols - a;
    final inTop = y < a;
    final inBottom = y >= rows - a;
    return (inLeft || inRight) && (inTop || inBottom);
  }
}

/// Recipe payload model for `Punch Matrix v1`.
/// Encoding and decoding are owned exclusively by Kotlin `BraunPunchCodec`.
class PunchPayload {
  const PunchPayload({
    required this.isTrack,
    required this.isRolling,
    required this.usesBuiltinCaption,
    required this.paletteIndex,
    required this.frequencyMhz,
    required this.bpm,
    required this.builtinStationIdx,
    required this.seed,
    required this.title,
    required this.stationName,
    required this.caption,
    required this.lyrics,
  });

  /// True for a specific track recipe carrying a pinned [seed] (including valid
  /// `seed == 0`). False for a pure station recipe where callers should allocate
  /// the next rolling seed (`seedOverride == null`).
  final bool isTrack;
  final bool isRolling;
  final bool usesBuiltinCaption;
  final int paletteIndex; // 0..7
  final double frequencyMhz; // 88.0..108.0
  final int bpm; // 60..160
  final int builtinStationIdx; // 0..6 or 255
  final int seed; // uint32; meaningful when isTrack == true (0 is valid)
  final String title;
  final String stationName;
  final String caption;
  final String lyrics;

  PunchPayload withoutLyrics() => PunchPayload(
    isTrack: false,
    isRolling: isRolling,
    usesBuiltinCaption: usesBuiltinCaption,
    paletteIndex: paletteIndex,
    frequencyMhz: frequencyMhz,
    bpm: bpm,
    builtinStationIdx: builtinStationIdx,
    seed: seed,
    title: title,
    stationName: stationName,
    caption: caption,
    lyrics: '',
  );

  Map<String, Object?> toMap() => <String, Object?>{
    'isTrack': isTrack,
    'isRolling': isRolling,
    'usesBuiltinCaption': usesBuiltinCaption,
    'paletteIndex': paletteIndex,
    'frequencyMhz': frequencyMhz,
    'bpm': bpm,
    'builtinStationIdx': builtinStationIdx,
    'seed': seed & 0xFFFFFFFF,
    'title': title,
    'stationName': stationName,
    'caption': caption,
    'lyrics': lyrics,
  };

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is PunchPayload &&
          other.isTrack == isTrack &&
          other.isRolling == isRolling &&
          other.usesBuiltinCaption == usesBuiltinCaption &&
          other.paletteIndex == paletteIndex &&
          (other.frequencyMhz - frequencyMhz).abs() < 0.05 &&
          other.bpm == bpm &&
          other.builtinStationIdx == builtinStationIdx &&
          other.seed == seed &&
          other.title == title &&
          other.stationName == stationName &&
          other.caption == caption &&
          other.lyrics == lyrics;

  @override
  int get hashCode => Object.hash(
    isTrack,
    isRolling,
    usesBuiltinCaption,
    paletteIndex,
    (frequencyMhz * 10).round(),
    bpm,
    builtinStationIdx,
    seed,
    title,
    stationName,
    caption,
    lyrics,
  );
}

/// Encoded matrix returned by Kotlin `BraunPunchCodec` for rendering on the speaker grille.
class PunchMatrix {
  const PunchMatrix({
    required this.tier,
    required this.bits,
    required this.payloadBytes,
    required this.isDeflated,
  });

  final PunchTier tier;

  /// Row-major grid bits (`length == tier.cols * tier.rows`). Anchor cells are 0.
  final Uint8List bits;
  final int payloadBytes;
  final bool isDeflated;

  int bitAt(int x, int y) => bits[y * tier.cols + x];
}

/// Categorizes why a [PunchPayload] could not be encoded into `Punch Matrix v1`.
enum PunchExceedReason {
  /// A single metadata field exceeded its character cap before compression.
  fieldTooLong,

  /// The UTF-8 payload exceeded `maxDecompressedBytes` or compressed bytes
  /// exceeded `PunchTier.t2.maxPayloadBytes`.
  compressedTooLarge,
}

class PunchCapacityExceeded implements Exception {
  const PunchCapacityExceeded({
    required this.requiredBytes,
    required this.maxBytes,
    this.reason = PunchExceedReason.compressedTooLarge,
    this.fieldName,
  });

  final int requiredBytes;
  final int maxBytes;
  final PunchExceedReason reason;
  final String? fieldName;

  @override
  String toString() =>
      'PunchCapacityExceeded(reason: ${reason.name}, field: $fieldName, required: $requiredBytes, max: $maxBytes)';
}

/// Shared protocol constants for `Punch Matrix v1`.
/// All GF(256) Reed-Solomon, Deflate, CRC16, and bit-packing logic lives in
/// Kotlin `io.bellbird.tts.music.BraunPunchCodec` (single source of truth).
class BraunPunchCodec {
  const BraunPunchCodec._();

  static const int customStationIdx = 255;
  static const int maxBuiltinStationIdx = 6;
  static const int maxPaletteIndex = 7;

  static const int maxTitleChars = 80;
  static const int maxStationNameChars = 40;
  static const int maxCaptionChars = 512;
  static const int maxLyricsChars = 2048;
}

/// Typed result parsed from the native `musicEncodePunchPoster` response map.
class EncodedPunchMatrixResult {
  const EncodedPunchMatrixResult.ok(this.matrix)
    : overflow = null,
      canFitWithoutLyrics = false,
      errorReason = null;

  const EncodedPunchMatrixResult.overflow(
    this.overflow, {
    required this.canFitWithoutLyrics,
  }) : matrix = null,
       errorReason = null;

  const EncodedPunchMatrixResult.error(this.errorReason)
    : matrix = null,
      overflow = null,
      canFitWithoutLyrics = false;

  final PunchMatrix? matrix;
  final PunchCapacityExceeded? overflow;
  final bool canFitWithoutLyrics;
  final String? errorReason;
}

/// Parses a native response from `musicEncodePunchPoster` into a typed result.
EncodedPunchMatrixResult parseEncodedPunchMatrixResult(
  Map<String, dynamic>? raw,
) {
  if (raw == null) {
    return const EncodedPunchMatrixResult.error('channel_error');
  }
  if (raw['ok'] == true) {
    final tierRaw = raw['tierId'];
    final bitsRaw = raw['bits'];
    final payloadBytesRaw = raw['payloadBytes'];
    final tier =
        tierRaw is num &&
            tierRaw.isFinite &&
            tierRaw == tierRaw.truncateToDouble()
        ? PunchTier.byId(tierRaw.toInt())
        : null;
    final bits = bitsRaw is Uint8List
        ? bitsRaw
        : (bitsRaw is List<int> ? Uint8List.fromList(bitsRaw) : null);
    if (tier == null ||
        bits == null ||
        bits.length != tier.cols * tier.rows ||
        payloadBytesRaw is! num ||
        !payloadBytesRaw.isFinite ||
        payloadBytesRaw != payloadBytesRaw.truncateToDouble() ||
        payloadBytesRaw.toInt() < 0) {
      return const EncodedPunchMatrixResult.error('invalid_response');
    }
    return EncodedPunchMatrixResult.ok(
      PunchMatrix(
        tier: tier,
        bits: bits,
        payloadBytes: payloadBytesRaw.toInt(),
        isDeflated: raw['isDeflated'] == true,
      ),
    );
  }
  final reasonRaw = raw['reason'];
  if (reasonRaw != null && reasonRaw is! String) {
    return const EncodedPunchMatrixResult.error('invalid_response');
  }
  final reason = reasonRaw as String?;
  if (reason == 'fieldTooLong' || reason == 'compressedTooLarge') {
    final requiredRaw = raw['requiredBytes'];
    final maxRaw = raw['maxBytes'];
    final fieldNameRaw = raw['fieldName'];
    if (fieldNameRaw != null && fieldNameRaw is! String) {
      return const EncodedPunchMatrixResult.error('invalid_response');
    }
    final fieldName = fieldNameRaw as String?;
    final requiredBytes = requiredRaw is num && requiredRaw.isFinite
        ? requiredRaw.toInt()
        : 0;
    final maxBytes = maxRaw is num && maxRaw.isFinite
        ? maxRaw.toInt()
        : PunchTier.t2.maxPayloadBytes;
    return EncodedPunchMatrixResult.overflow(
      PunchCapacityExceeded(
        requiredBytes: requiredBytes,
        maxBytes: maxBytes,
        reason: reason == 'fieldTooLong'
            ? PunchExceedReason.fieldTooLong
            : PunchExceedReason.compressedTooLarge,
        fieldName: fieldName,
      ),
      canFitWithoutLyrics: raw['canFitWithoutLyrics'] == true,
    );
  }
  return EncodedPunchMatrixResult.error(reason ?? 'encode_failed');
}
