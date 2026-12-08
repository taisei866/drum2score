# drum2score

ドラムの音源をブラウザに入れるだけで、AIが譜面（MusicXML / MIDI）に書き起こすWebアプリです。処理はすべてブラウザ内で完結し、音源は外部に送信されません。

- 判定：キック／スネア／タム／ハイハット／シンバル（5種類）
- 4/4拍子。16分音符・8分3連・16分6連を拍ごとに自動判別し、シャッフルは「Shuffle」表記に
- テンポの揺れに追従（拍追跡）、ゴーストノートは小さく表示（MusicXMLではカッコ付き）
- BPM・感度・小節の頭は画面で調整できます
- MusicXML は MuseScore で開いて手直しできます

## クレジットとライセンス
- 打点判定モデル：ADTOF（M. Zehren, M. Alunno, P. Bientinesi）の PyTorch 移植版 [xavriley/ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch) を ONNX に変換したもの（`model.onnx`）
- 元モデルが [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) のため、本リポジトリも同ライセンス（非商用）で公開しています
- 譜面表示：[OpenSheetMusicDisplay](https://opensheetmusicdisplay.org/)、推論：[ONNX Runtime Web](https://onnxruntime.ai/)
