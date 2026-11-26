// Written by tools/vad_tune_harry.py (public data + the hand-marked club tracks): the vocal-activity detector's numbers per
// stems model. Included inside needle_vad.cpp. Change nothing by hand; a change needs a new `method` string (0.2 N2).
constexpr float kTagInstrumentalBelow = 0.03f, kTagSparseBelow = 0.2f;
const VadParams kVadParams[] = {
    {"NEEDLE001", "NEEDLE001-vad 3", {0.0f, -24.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, {0.0f, 0.33333333f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, 0.73105858f, 0.26894142f, 1200, 200},
    {"htdemucs", "NEEDLE001-vad 2", {-32.153429f, -39.338127f, -7.6205558f, -11.05748f, -7.3449256f, 0.0f, 0.0f, 0.0f, 0.0f}, {24.249324f, 25.055994f, 9.9931567f, 8.3082756f, 9.2460573f, 1.0f, 1.0f, 1.0f, 1.0f}, {1.5443355f, 1.6541665f, 1.0013694f, 0.62650919f, 0.4994838f, 0.0f, 0.0f, 0.0f, 0.0f}, -1.189201f, 0.75f, 0.65f, 150, 800},
    {"roformer", "NEEDLE001-vad 1", {-23.392036f, -30.473429f, -8.524148f, -12.824153f, -7.3992305f, -23.393148f, -30.473186f, 0.0f, 0.0f}, {22.030128f, 23.605755f, 11.994452f, 8.722414f, 11.803257f, 21.169918f, 22.825182f, 1.0f, 1.0f}, {0.38626911f, 0.59859694f, 1.5551449f, 0.50613141f, 0.54357395f, 0.71653335f, 1.4484447f, 0.0f, 0.0f}, 0.18129268f, 0.8f, 0.7f, 500, 100},
};
