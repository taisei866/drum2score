# drum2score

ドラムの音源をブラウザに入れるだけで、AIが譜面（MusicXML / MIDI）に書き起こすWebアプリです。処理はすべてブラウザ内で完結し、音源は外部に送信されません。

- 判定：キック／スネア（ゴーストノート）／タム（ハイ・ミッド・フロア）／ハイハット（オープン・クローズ）／ライド／クラッシュ
- 4/4拍子。16分音符・8分3連・16分6連を拍ごとに自動判別し、シャッフルは「Shuffle」表記に
- テンポの揺れに追従（拍追跡）、ゴーストノートは小さく表示（MusicXMLではカッコ付き）
- BPM・感度・小節の頭は画面で調整できます
- MusicXML は MuseScore で開いて手直しできます

## 精度（MDB Drums 23曲・クロスバリデーションで未学習の曲に対して評価）
| 指標 | ドラム単体 | バンド音源 |
|---|---|---|
| 打点検出 F値（5種） | 0.926（元モデル 0.853） | 0.832（元モデル 0.796） |
| 譜面一致 F値（位置＋パーツ） | 0.894（元モデル 0.833） | 0.801（元モデル 0.773） |
| ゴーストノート F値 | 0.772（元モデル 0.454） | 0.461（元モデル 0.241） |

ジャンル別・曲別の詳細は `EVALUATION.md` を参照してください。

## クレジットとライセンス
- 打点判定モデル：ADTOF（M. Zehren, M. Alunno, P. Bientinesi）の PyTorch 移植版 [xavriley/ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch) を ONNX に変換したもの（`model_base.onnx`）と、それを [MDB Drums](https://github.com/CarlSouthall/MDBDrums)（CC BY-NC-SA 4.0）で追加学習したもの（`model.onnx`）
- 元モデルが [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) のため、本リポジトリも同ライセンス（非商用）で公開しています
- 譜面表示：[OpenSheetMusicDisplay](https://opensheetmusicdisplay.org/)、推論：[ONNX Runtime Web](https://onnxruntime.ai/)
