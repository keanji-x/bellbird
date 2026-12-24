import 'dart:convert';
import 'dart:io';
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

/// Decoded or encodable recipe payload for `Punch Matrix v1`.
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
  final int paletteIndex; // 0..4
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

/// Encoded matrix ready for rendering on the Braun perforated speaker grille.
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

class PunchDecodeException implements Exception {
  const PunchDecodeException(this.reason);

  final String reason;

  @override
  String toString() => 'PunchDecodeException($reason)';
}

/// Pure-Dart implementation of the Bellbird `Punch Matrix v1` codec.
/// Byte-for-byte compatible with Kotlin `BraunPunchCodec`.
class BraunPunchCodec {
  const BraunPunchCodec._();

  static const int magic0 = 0xBB;
  static const int magic1 = 0x51;
  static const int headerSize = 8;
  static const int frameHeaderSize = 7; // magic(2) + tier(1) + len(2) + crc16(2)
  static const int maxDecompressedBytes = 8192;
  static const int customStationIdx = 255;
  static const int maxBuiltinStationIdx = 6;
  static const int maxPaletteIndex = 4;

  static const int maxTitleChars = 80;
  static const int maxStationNameChars = 40;
  static const int maxCaptionChars = 512;
  static const int maxLyricsChars = 2048;

  static const int _flagIsTrack = 0x80;
  static const int _flagIsRolling = 0x40;
  static const int _flagUsesBuiltinCaption = 0x20;
  static const int _flagIsDeflated = 0x10;
  static const int _maskSeedBase = 0xBB51A347;

  static final ZLibCodec _rawZlib = ZLibCodec(raw: true, level: 9);

  /// Encodes [payload] into the smallest tier (`T0`, `T1`, or `T2`) that fits.
  /// Throws [PunchCapacityExceeded] if it exceeds `T2` net payload bytes.
  static PunchMatrix encode(PunchPayload payload) {
    final packed = _serializePayload(payload);
    final tier = _selectTier(packed.bytes.length);
    if (tier == null) {
      throw PunchCapacityExceeded(
        requiredBytes: packed.bytes.length,
        maxBytes: PunchTier.t2.maxPayloadBytes,
        reason: PunchExceedReason.compressedTooLarge,
      );
    }
    final codeword = encodeFrameBytes(tier, packed.bytes);
    _applyMask(codeword, tier.id);
    final bits = _packCodewordToGrid(tier, codeword);
    return PunchMatrix(
      tier: tier,
      bits: bits,
      payloadBytes: packed.bytes.length,
      isDeflated: packed.isDeflated,
    );
  }

  /// Measures how many payload bytes [payload] needs after optional Raw Deflate.
  static ({int bytes, bool isDeflated, PunchTier? tier}) measure(
    PunchPayload payload,
  ) {
    final packed = _serializePayload(payload);
    return (
      bytes: packed.bytes.length,
      isDeflated: packed.isDeflated,
      tier: _selectTier(packed.bytes.length),
    );
  }

  /// Decodes a rendered grid [bits] of the specified [tier].
  static PunchPayload decodeGrid(PunchTier tier, Uint8List bits) {
    if (bits.length != tier.cols * tier.rows) {
      throw const PunchDecodeException('grid_size_mismatch');
    }
    final codeword = _unpackGridToCodeword(tier, bits);
    return decodeCodeword(tier, codeword);
  }

  /// Decodes a masked interleaved RS codeword for [tier].
  static PunchPayload decodeCodeword(PunchTier tier, Uint8List maskedCodeword) {
    if (maskedCodeword.length != tier.totalBytes) {
      throw const PunchDecodeException('codeword_size_mismatch');
    }
    final codeword = Uint8List.fromList(maskedCodeword);
    _applyMask(codeword, tier.id);
    final frameBytes = _rsDecodeInterleaved(tier, codeword);
    if (frameBytes[0] != magic0 || frameBytes[1] != magic1) {
      throw const PunchDecodeException('bad_magic');
    }
    if (frameBytes[2] != tier.id) {
      throw const PunchDecodeException('tier_mismatch');
    }
    final payloadLen = (frameBytes[3] << 8) | frameBytes[4];
    if (payloadLen < headerSize || payloadLen > tier.maxPayloadBytes) {
      throw const PunchDecodeException('invalid_payload_length');
    }
    final storedCrc = (frameBytes[5] << 8) | frameBytes[6];
    final computedCrc = _crc16Frame(frameBytes, payloadLen);
    if (storedCrc != computedCrc) {
      throw const PunchDecodeException('crc_mismatch');
    }
    final payloadBytes = Uint8List.sublistView(
      frameBytes,
      frameHeaderSize,
      frameHeaderSize + payloadLen,
    );
    return _deserializePayload(payloadBytes);
  }

  /// Builds the unmasked interleaved RS codeword for [tier] and [payloadBytes].
  /// Exposed for deterministic cross-language test vector verification.
  static Uint8List encodeFrameBytes(PunchTier tier, Uint8List payloadBytes) {
    if (payloadBytes.length < headerSize ||
        payloadBytes.length > tier.maxPayloadBytes) {
      throw PunchCapacityExceeded(
        requiredBytes: payloadBytes.length,
        maxBytes: tier.maxPayloadBytes,
      );
    }
    final frame = Uint8List(tier.totalDataBytes);
    frame[0] = magic0;
    frame[1] = magic1;
    frame[2] = tier.id;
    frame[3] = (payloadBytes.length >> 8) & 0xFF;
    frame[4] = payloadBytes.length & 0xFF;
    frame.setRange(frameHeaderSize, frameHeaderSize + payloadBytes.length, payloadBytes);
    final crc = _crc16Frame(frame, payloadBytes.length);
    frame[5] = (crc >> 8) & 0xFF;
    frame[6] = crc & 0xFF;
    return _rsEncodeInterleaved(tier, frame);
  }

  /// Returns the serialized payload bytes (8B header + optional deflated UTF-8 body).
  static Uint8List serializePayloadBytes(PunchPayload payload) =>
      _serializePayload(payload).bytes;

  static PunchTier? _selectTier(int len) {
    for (final tier in PunchTier.all) {
      if (len <= tier.maxPayloadBytes) return tier;
    }
    return null;
  }

  static ({Uint8List bytes, bool isDeflated}) _serializePayload(
    PunchPayload payload,
  ) {
    final freqOffset = ((payload.frequencyMhz.clamp(88.0, 108.0) - 88.0) * 10.0)
        .round()
        .clamp(0, 200);
    final bpmOffset = (payload.bpm.clamp(60, 160) - 60).clamp(0, 100);
    final paletteIdx = payload.paletteIndex.clamp(0, maxPaletteIndex);
    final builtinIdx =
        (payload.builtinStationIdx >= 0 &&
            payload.builtinStationIdx <= maxBuiltinStationIdx)
        ? payload.builtinStationIdx
        : customStationIdx;
    if (payload.usesBuiltinCaption &&
        (builtinIdx < 0 || builtinIdx > maxBuiltinStationIdx)) {
      throw const PunchDecodeException('contradictory_builtin_flag');
    }

    final title = _cleanSingleLine(payload.title);
    final stationName = payload.usesBuiltinCaption
        ? ''
        : _cleanSingleLine(payload.stationName);
    final caption = payload.usesBuiltinCaption
        ? ''
        : _cleanSingleLine(payload.caption);
    final lyrics = _cleanLyrics(payload.lyrics);

    if (title.length > maxTitleChars) {
      throw PunchCapacityExceeded(
        requiredBytes: title.length,
        maxBytes: maxTitleChars,
        reason: PunchExceedReason.fieldTooLong,
        fieldName: 'title',
      );
    }
    if (stationName.length > maxStationNameChars) {
      throw PunchCapacityExceeded(
        requiredBytes: stationName.length,
        maxBytes: maxStationNameChars,
        reason: PunchExceedReason.fieldTooLong,
        fieldName: 'stationName',
      );
    }
    if (caption.length > maxCaptionChars) {
      throw PunchCapacityExceeded(
        requiredBytes: caption.length,
        maxBytes: maxCaptionChars,
        reason: PunchExceedReason.fieldTooLong,
        fieldName: 'caption',
      );
    }
    if (lyrics.length > maxLyricsChars) {
      throw PunchCapacityExceeded(
        requiredBytes: lyrics.length,
        maxBytes: maxLyricsChars,
        reason: PunchExceedReason.fieldTooLong,
        fieldName: 'lyrics',
      );
    }

    final rawText = utf8.encode('$title\u0000$stationName\u0000$caption\u0000$lyrics');
    if (rawText.length > maxDecompressedBytes) {
      throw PunchCapacityExceeded(
        requiredBytes: rawText.length,
        maxBytes: maxDecompressedBytes,
        reason: PunchExceedReason.compressedTooLarge,
        fieldName: 'payload',
      );
    }
    final deflated = _rawZlib.encode(rawText);
    final useDeflate = deflated.length < rawText.length;
    final body = useDeflate ? Uint8List.fromList(deflated) : Uint8List.fromList(rawText);

    int flags = paletteIdx & 0x0F;
    if (payload.isTrack) flags |= _flagIsTrack;
    if (payload.isRolling) flags |= _flagIsRolling;
    if (payload.usesBuiltinCaption) flags |= _flagUsesBuiltinCaption;
    if (useDeflate) flags |= _flagIsDeflated;

    final out = Uint8List(headerSize + body.length);
    out[0] = flags;
    out[1] = freqOffset;
    out[2] = bpmOffset;
    out[3] = builtinIdx;
    final seed = payload.seed & 0xFFFFFFFF;
    out[4] = (seed >> 24) & 0xFF;
    out[5] = (seed >> 16) & 0xFF;
    out[6] = (seed >> 8) & 0xFF;
    out[7] = seed & 0xFF;
    out.setRange(headerSize, out.length, body);
    return (bytes: out, isDeflated: useDeflate);
  }

  static PunchPayload _deserializePayload(Uint8List bytes) {
    if (bytes.length < headerSize) {
      throw const PunchDecodeException('payload_too_short');
    }
    final flags = bytes[0];
    final paletteIdx = flags & 0x0F;
    if (paletteIdx > maxPaletteIndex) {
      throw const PunchDecodeException('invalid_palette');
    }
    final isTrack = (flags & _flagIsTrack) != 0;
    final isRolling = (flags & _flagIsRolling) != 0;
    final usesBuiltinCaption = (flags & _flagUsesBuiltinCaption) != 0;
    final isDeflated = (flags & _flagIsDeflated) != 0;

    final freqOffset = bytes[1];
    final bpmOffset = bytes[2];
    if (freqOffset > 200 || bpmOffset > 100) {
      throw const PunchDecodeException('header_out_of_range');
    }
    final builtinIdx = bytes[3];
    if (builtinIdx > maxBuiltinStationIdx && builtinIdx != customStationIdx) {
      throw const PunchDecodeException('invalid_station_index');
    }
    if (usesBuiltinCaption &&
        (builtinIdx < 0 || builtinIdx > maxBuiltinStationIdx)) {
      throw const PunchDecodeException('contradictory_builtin_flag');
    }
    final seed =
        ((bytes[4] << 24) | (bytes[5] << 16) | (bytes[6] << 8) | bytes[7]) &
        0xFFFFFFFF;

    final bodyBytes = Uint8List.sublistView(bytes, headerSize);
    final Uint8List rawTextBytes;
    if (isDeflated) {
      rawTextBytes = _inflateBounded(bodyBytes, maxDecompressedBytes);
    } else {
      if (bodyBytes.length > maxDecompressedBytes) {
        throw const PunchDecodeException('body_too_large');
      }
      rawTextBytes = bodyBytes;
    }

    final String text;
    try {
      text = utf8.decode(rawTextBytes, allowMalformed: false);
    } on FormatException {
      throw const PunchDecodeException('invalid_utf8');
    }
    final parts = text.split('\u0000');
    if (parts.length != 4) {
      throw const PunchDecodeException('invalid_field_count');
    }
    final title = _cleanSingleLine(parts[0]);
    final stationName = _cleanSingleLine(parts[1]);
    final caption = _cleanSingleLine(parts[2]);
    final lyrics = _cleanLyrics(parts[3]);
    if (title.length > maxTitleChars ||
        stationName.length > maxStationNameChars ||
        caption.length > maxCaptionChars ||
        lyrics.length > maxLyricsChars) {
      throw const PunchDecodeException('field_too_long');
    }
    return PunchPayload(
      isTrack: isTrack,
      isRolling: isRolling,
      usesBuiltinCaption: usesBuiltinCaption,
      paletteIndex: paletteIdx,
      frequencyMhz: double.parse((88.0 + freqOffset * 0.1).toStringAsFixed(1)),
      bpm: 60 + bpmOffset,
      builtinStationIdx: builtinIdx,
      seed: seed,
      title: title,
      stationName: stationName,
      caption: caption,
      lyrics: lyrics,
    );
  }

  static Uint8List _inflateBounded(Uint8List input, int maxBytes) {
    final converter = ZLibDecoder(raw: true);
    final sink = _BoundedByteSink(maxBytes);
    try {
      final chunked = converter.startChunkedConversion(sink);
      chunked.add(input);
      chunked.close();
    } on PunchDecodeException {
      rethrow;
    } catch (_) {
      throw const PunchDecodeException('inflate_failed');
    }
    return sink.toBytes();
  }

  static String _cleanSingleLine(String input) => input
      .replaceAll(RegExp(r'[\x00-\x1F\x7F]+'), ' ')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();

  static String _cleanLyrics(String input) => input
      .replaceAll('\r\n', '\n')
      .replaceAll('\r', '\n')
      .replaceAll(RegExp(r'[\x00-\x09\x0B-\x1F\x7F]+'), '')
      .trim();

  static int _crc16Frame(Uint8List frame, int payloadLen) {
    var crc = 0xFFFF;
    void feed(int b) {
      crc ^= (b & 0xFF) << 8;
      for (var i = 0; i < 8; i++) {
        if ((crc & 0x8000) != 0) {
          crc = ((crc << 1) ^ 0x1021) & 0xFFFF;
        } else {
          crc = (crc << 1) & 0xFFFF;
        }
      }
    }

    for (var i = 0; i < 5; i++) {
      feed(frame[i]);
    }
    for (var i = 0; i < payloadLen; i++) {
      feed(frame[frameHeaderSize + i]);
    }
    return crc;
  }

  static void _applyMask(Uint8List bytes, int tierId) {
    var state = (_maskSeedBase ^ ((tierId * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF;
    if (state == 0) state = 0x6D2B79F5;
    for (var i = 0; i < bytes.length; i++) {
      state ^= (state << 13) & 0xFFFFFFFF;
      state ^= (state >> 17) & 0xFFFFFFFF;
      state ^= (state << 5) & 0xFFFFFFFF;
      bytes[i] = (bytes[i] ^ (state & 0xFF)) & 0xFF;
    }
  }

  static Uint8List _packCodewordToGrid(PunchTier tier, Uint8List codeword) {
    final bits = Uint8List(tier.cols * tier.rows);
    var bitIdx = 0;
    final totalCodewordBits = codeword.length * 8;
    for (var y = 0; y < tier.rows; y++) {
      for (var x = 0; x < tier.cols; x++) {
        if (tier.isAnchorCell(x, y)) continue;
        if (bitIdx < totalCodewordBits) {
          final byteVal = codeword[bitIdx >> 3];
          bits[y * tier.cols + x] = (byteVal >> (7 - (bitIdx & 7))) & 1;
        } else {
          bits[y * tier.cols + x] = (x + y) & 1;
        }
        bitIdx++;
      }
    }
    return bits;
  }

  static Uint8List _unpackGridToCodeword(PunchTier tier, Uint8List bits) {
    final codeword = Uint8List(tier.totalBytes);
    var bitIdx = 0;
    final totalCodewordBits = codeword.length * 8;
    for (var y = 0; y < tier.rows; y++) {
      for (var x = 0; x < tier.cols; x++) {
        if (tier.isAnchorCell(x, y)) continue;
        if (bitIdx >= totalCodewordBits) break;
        if (bits[y * tier.cols + x] != 0) {
          codeword[bitIdx >> 3] |= 1 << (7 - (bitIdx & 7));
        }
        bitIdx++;
      }
      if (bitIdx >= totalCodewordBits) break;
    }
    return codeword;
  }

  static Uint8List _rsEncodeInterleaved(PunchTier tier, Uint8List data) {
    final bCount = tier.rsBlocks;
    final ecc = tier.eccPerBlock;
    final totalK = tier.totalDataBytes;
    final out = Uint8List(tier.totalBytes);
    final parityBlocks = List<Uint8List>.generate(bCount, (b) {
      final blockLen = _blockDataLen(totalK, bCount, b);
      final block = Uint8List(blockLen);
      for (var i = 0; i < blockLen; i++) {
        block[i] = data[i * bCount + b];
      }
      return _Gf256Rs.encode(block, ecc);
    });
    for (var i = 0; i < totalK; i++) {
      out[i] = data[i];
    }
    var pos = totalK;
    for (var p = 0; p < ecc; p++) {
      for (var b = 0; b < bCount; b++) {
        out[pos++] = parityBlocks[b][p];
      }
    }
    return out;
  }

  static Uint8List _rsDecodeInterleaved(PunchTier tier, Uint8List codeword) {
    final bCount = tier.rsBlocks;
    final ecc = tier.eccPerBlock;
    final totalK = tier.totalDataBytes;
    final data = Uint8List(totalK);
    for (var b = 0; b < bCount; b++) {
      final blockLen = _blockDataLen(totalK, bCount, b);
      final block = Uint8List(blockLen + ecc);
      for (var i = 0; i < blockLen; i++) {
        block[i] = codeword[i * bCount + b];
      }
      for (var p = 0; p < ecc; p++) {
        block[blockLen + p] = codeword[totalK + p * bCount + b];
      }
      final corrected = _Gf256Rs.decode(block, ecc);
      if (corrected == null) {
        throw const PunchDecodeException('rs_uncorrectable');
      }
      for (var i = 0; i < blockLen; i++) {
        data[i * bCount + b] = corrected[i];
      }
    }
    return data;
  }

  static int _blockDataLen(int totalK, int numBlocks, int blockIdx) {
    final base = totalK ~/ numBlocks;
    final rem = totalK % numBlocks;
    return base + (blockIdx < rem ? 1 : 0);
  }
}

class _BoundedByteSink implements Sink<List<int>> {
  _BoundedByteSink(this.maxBytes);

  final int maxBytes;
  final BytesBuilder _builder = BytesBuilder(copy: false);
  int _count = 0;

  @override
  void add(List<int> data) {
    _count += data.length;
    if (_count > maxBytes) {
      throw const PunchDecodeException('decompressed_too_large');
    }
    _builder.add(data);
  }

  @override
  void close() {}

  Uint8List toBytes() => _builder.toBytes();
}

/// GF(256) Reed-Solomon codec with primitive polynomial `0x11D` (first consecutive root = 0).
class _Gf256Rs {
  static final Uint8List _exp = Uint8List(512);
  static final Uint8List _log = Uint8List(256);
  static bool _initialized = false;

  static void _ensureTables() {
    if (_initialized) return;
    var x = 1;
    for (var i = 0; i < 255; i++) {
      _exp[i] = x;
      _log[x] = i;
      x <<= 1;
      if ((x & 0x100) != 0) x ^= 0x11D;
    }
    for (var i = 255; i < 512; i++) {
      _exp[i] = _exp[i - 255];
    }
    _initialized = true;
  }

  static int _mul(int a, int b) =>
      (a == 0 || b == 0) ? 0 : _exp[_log[a] + _log[b]];

  static int _div(int a, int b) {
    if (a == 0) return 0;
    if (b == 0) throw StateError('gf_div_by_zero');
    return _exp[(_log[a] + 255 - _log[b]) % 255];
  }

  static Uint8List _polyMul(Uint8List p, Uint8List q) {
    final out = Uint8List(p.length + q.length - 1);
    for (var j = 0; j < q.length; j++) {
      for (var i = 0; i < p.length; i++) {
        out[i + j] ^= _mul(p[i], q[j]);
      }
    }
    return out;
  }

  static Uint8List _polyScale(Uint8List p, int x) {
    final out = Uint8List(p.length);
    for (var i = 0; i < p.length; i++) {
      out[i] = _mul(p[i], x);
    }
    return out;
  }

  static int _polyEval(Uint8List p, int x) {
    var y = p[0];
    for (var i = 1; i < p.length; i++) {
      y = _mul(y, x) ^ p[i];
    }
    return y;
  }

  static int _polyEvalLow(Uint8List p, int x) {
    var y = 0;
    var xPow = 1;
    for (var i = 0; i < p.length; i++) {
      if (p[i] != 0) y ^= _mul(p[i], xPow);
      xPow = _mul(xPow, x);
    }
    return y;
  }

  static Uint8List _polyAddLow(Uint8List p, Uint8List q) {
    final maxLen = p.length > q.length ? p.length : q.length;
    final out = Uint8List(maxLen);
    for (var i = 0; i < p.length; i++) {
      out[i] = p[i];
    }
    for (var i = 0; i < q.length; i++) {
      out[i] ^= q[i];
    }
    return out;
  }

  static Uint8List _generator(int ecc) {
    var g = Uint8List.fromList([1]);
    for (var i = 0; i < ecc; i++) {
      g = _polyMul(g, Uint8List.fromList([1, _exp[i]]));
    }
    return g;
  }

  static Uint8List encode(Uint8List msg, int ecc) {
    _ensureTables();
    final gen = _generator(ecc);
    final rem = Uint8List(msg.length + ecc);
    rem.setRange(0, msg.length, msg);
    for (var i = 0; i < msg.length; i++) {
      final coef = rem[i];
      if (coef != 0) {
        for (var j = 1; j < gen.length; j++) {
          rem[i + j] ^= _mul(gen[j], coef);
        }
      }
    }
    return Uint8List.sublistView(rem, msg.length);
  }

  static Uint8List? decode(Uint8List msgIn, int ecc) {
    _ensureTables();
    final msg = Uint8List.fromList(msgIn);
    final synd = Uint8List(ecc);
    var hasError = false;
    for (var i = 0; i < ecc; i++) {
      final s = _polyEval(msg, _exp[i]);
      synd[i] = s;
      if (s != 0) hasError = true;
    }
    if (!hasError) {
      return Uint8List.sublistView(msg, 0, msg.length - ecc);
    }

    // Berlekamp-Massey (low-degree-first: Lambda[0] == 1)
    var errLoc = Uint8List.fromList([1]);
    var oldLoc = Uint8List.fromList([1]);
    var l = 0;
    for (var n = 0; n < ecc; n++) {
      var delta = synd[n];
      for (var j = 1; j <= l && j < errLoc.length; j++) {
        if (errLoc[j] != 0 && synd[n - j] != 0) {
          delta ^= _mul(errLoc[j], synd[n - j]);
        }
      }
      final shiftedOld = Uint8List(oldLoc.length + 1);
      shiftedOld.setRange(1, shiftedOld.length, oldLoc);
      oldLoc = shiftedOld;
      if (delta != 0) {
        final term = _polyScale(oldLoc, delta);
        if (2 * l <= n) {
          oldLoc = _polyScale(errLoc, _div(1, delta));
          l = n + 1 - l;
        }
        errLoc = _polyAddLow(errLoc, term);
      }
    }
    var top = errLoc.length - 1;
    while (top > 0 && errLoc[top] == 0) {
      top--;
    }
    errLoc = Uint8List.sublistView(errLoc, 0, top + 1);
    final numErrors = errLoc.length - 1;
    if (numErrors <= 0 || numErrors * 2 > ecc) return null;

    // Chien search (degree d = len - 1 - pos, root = alpha^(-d))
    final errPos = <int>[];
    final len = msg.length;
    for (var pos = 0; pos < len; pos++) {
      final d = (len - 1 - pos) % 255;
      final xInv = _exp[(255 - d) % 255];
      if (_polyEvalLow(errLoc, xInv) == 0) {
        errPos.add(pos);
      }
    }
    if (errPos.length != numErrors) return null;

    // Error evaluator Omega(z) = S(z) * Lambda(z) mod z^ecc (low-degree-first)
    final omega = Uint8List(ecc);
    for (var i = 0; i < ecc; i++) {
      final si = synd[i];
      if (si == 0) continue;
      for (var j = 0; j < errLoc.length && i + j < ecc; j++) {
        if (errLoc[j] != 0) {
          omega[i + j] ^= _mul(si, errLoc[j]);
        }
      }
    }

    // Formal derivative Lambda'(z) in GF(2^m): odd-degree coeffs move down by 1
    final errLocPrime = Uint8List(errLoc.length > 1 ? errLoc.length - 1 : 1);
    for (var i = 1; i < errLoc.length; i += 2) {
      errLocPrime[i - 1] = errLoc[i];
    }

    // Forney algorithm (FCR = 0): e_k = X_k * Omega(X_k^-1) / Lambda'(X_k^-1)
    for (final pos in errPos) {
      final d = (len - 1 - pos) % 255;
      final x = _exp[d];
      final xInv = _exp[(255 - d) % 255];
      final denom = _polyEvalLow(errLocPrime, xInv);
      if (denom == 0) return null;
      final y = _polyEvalLow(omega, xInv);
      final mag = _div(_mul(x, y), denom);
      msg[pos] ^= mag;
    }

    // Re-verify syndromes
    for (var i = 0; i < ecc; i++) {
      if (_polyEval(msg, _exp[i]) != 0) return null;
    }
    return Uint8List.sublistView(msg, 0, msg.length - ecc);
  }
}
