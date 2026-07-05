module.exports = function (api) {
  api.cache(true);
  return {
    presets: ['babel-preset-expo'],
    plugins: [
      // react-native-worklets-core handles 'worklet' directive transforms
      // for VisionCamera v4 frame processors.
      // NOTE: Do NOT add react-native-reanimated/plugin here — it conflicts
      // with worklets-core and crashes Metro's transform pipeline.
      'react-native-worklets-core/plugin',
    ],
  };
};
