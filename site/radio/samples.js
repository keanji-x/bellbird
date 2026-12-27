const cues = [
  [
    [0, ""],
    [9.1, "雨点爬上玻璃窗"],
    [11.65, "我用指尖画一扇门"],
    [14.7, "车门合上的那一瞬"],
    [17.75, "你刚好笑着转身"],
    [23.15, ""],
  ],
  [
    [0, "十月的晚风带着一点桂花的甜味，"],
    [3.38, "轻轻拂过老街尽头的木窗。"],
    [6.31, "屋里只亮着一盏暖黄色的台灯，"],
    [9.46, "桌上的茶正缓缓升起白色的水汽。"],
    [13.41, "她合上手里的旧相册，轻声说："],
    [16.4, "“原来不知不觉，"],
    [17.58, "已经过去这么多年了。”"],
    [19.36, "“那时候总觉得来日方长，"],
    [21.57, "连道别都说得那样匆忙。”"],
    [23.73, "窗外的雨点渐渐密了起来，"],
    [25.84, "敲在瓦片上，"],
    [27.2, "像在替谁把没说完的话慢慢讲完。"],
    [30.29, "她端起温热的茶轻轻抿了一口，"],
    [32.74, "露出淡淡的笑意："],
    [34.95, "“好在兜兜转转这么久，"],
    [36.5, "我们终究还是重逢了。”"],
  ],
];
const englishCues = [
  [
    [0, ""],
    [11.1, "Take the last train home under silver skies"],
    [13.8, "Hear the midnight wind as the river flies"],
    [16.2, "Hold the melody till the morning breaks"],
    [19, "Every quiet song is a light that wakes"],
    [22.2, ""],
  ],
  [
    [0, "Across the quiet harbor at dawn,"],
    [2.7, "the first sunlight touched the white sails."],
    [6.14, "A cool salt breeze carried"],
    [8, "the distant chime of a bronze bell."],
    [10.42, "The old captain leaned against the wooden rail"],
    [13.2, "and watched the mist lift."],
    [15.05, "Don't worry, he said softly,"],
    [17.16, "the long storm has finally passed."],
    [19.71, "Along the stone pier,"],
    [21.38, "fishing boats rocked gently"],
    [23.55, "in the rising tide."],
    [25.15, "Beyond the breakwater,"],
    [26.54, "the open sea waited under a clear golden sky."],
  ],
];

export const stations = [
  {
    model: "ACE Music V1 Flash",
    zh: {
      title: "末班车",
      seconds: 31,
      src: "audio/last-train-zh.mp3",
      lines: cues[0],
    },
    en: {
      title: "Last Train Home",
      seconds: 30,
      src: "audio/last-train-en.mp3",
      lines: englishCues[0],
    },
  },
  {
    model: "VoxCPM2",
    zh: {
      title: "秋风旧信",
      seconds: 39,
      src: "audio/autumn_letter.mp3",
      lines: cues[1],
    },
    en: {
      title: "Harbor Dawn",
      seconds: 30,
      src: "audio/en-harbor.mp3",
      lines: englishCues[1],
    },
  },
];
