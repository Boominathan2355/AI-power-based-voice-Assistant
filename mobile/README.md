# Voice Assistant Mobile Client (Expo / React Native)

Mobile client for Android and iOS that records your voice, sends it to your Intabox Linux server (`POST /api/v1/turn`), and plays back the Kokoro TTS reply.

## Prerequisites

- Node.js 18+
- **Expo Go** app installed on your Android/iOS phone (or Android Studio / Xcode)
- Intabox server running `assistant-api` (port `8000` or behind HTTPS reverse proxy)

## Run on Your Phone

```bash
cd mobile
npm install
npx expo start
```

1. Scan the QR code with **Expo Go** (Android) or the Camera app (iOS).
2. Tap **Settings** in the app header.
3. Enter your Intabox Server URL (e.g. `http://<YOUR_INTABOX_IP>:8000` or `https://voice.yourdomain.com`) and your `ASSISTANT_API_KEY`.
4. Tap **Save & Test**, then tap **Tap to Speak**.

## Build Android APK

Make sure `mobile/.env` contains your `EXPO_PUBLIC_SERVER_URL` and `EXPO_PUBLIC_API_KEY` before building.

### Option A: Cloud APK Build via Expo EAS (No Android Studio Needed)
```bash
cd mobile
npx eas-cli login
npx eas-cli build -p android --profile preview
```
EAS builds the `.apk` in the cloud and gives you a download/QR link to install directly on Android.

### Option B: Local APK Build (Requires Android Studio / SDK + JDK 17)
```bash
cd mobile
npx expo prebuild --platform android
cd android
./gradlew assembleRelease
```
Output APK: `android/app/build/outputs/apk/release/app-release.apk`
