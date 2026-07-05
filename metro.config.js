const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// Allow .tflite files to be bundled as static assets
// Required by react-native-fast-tflite for local model loading
config.resolver.assetExts.push('tflite');

module.exports = config;
