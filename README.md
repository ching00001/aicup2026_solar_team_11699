# AI CUP 2026 太陽能板瑕疵檢測與根因分析

```bash
python run_final.py                                      # 最終提交檔 → submissions/final.json（md5 ef8c2870）
python run_train.py --config configs/train_final.yaml    # 從原始資料重新訓練最終提交檔用到的全部模型
```

最終提交檔由三部分組成：模型推論（`configs/exp/qllxh_dio.yaml`）、23 步規則後處理（`src/postprocess.py`），以及 VLM 依影像生成的根因句。全部由程式自動產生，沒有人工標註，也沒有人工修改任何測試資料或預測結果。

- Public Leaderboard：0.9170661（crack 0.99412、hotspot 0.70795、solar_panel 0.94248、F1_TEXT 1.0）。
- 用提供的權重重跑，輸出逐位元相同。方法細節與實驗見技術報告。

## 目錄

```
run_final.py              最終提交檔：模型推論＋規則後處理＋根因句，最後跑官方格式檢查
run_train.py              從原始資料重訓全部模型（configs/train_final.yaml）
run_infer.py              只跑模型推論（一份設定檔），不含後處理
src/                      程式
configs/                  最終推論設定 exp/qllxh_dio.yaml 與它的繼承鏈（→ infer.yaml）、訓練設定 train_final.yaml
tools/download_models.py  依固定版本下載第三方模型
tools/check_weights.py    校驗權重檔（WEIGHTS_SHA256.txt）
WEIGHTS_SHA256.txt        權重檔清單、大小與 sha256
docs/final.manifest.json  產生最終提交檔時的 manifest：完整設定、每個階段的快取鍵、每步後處理的改動數與 md5
```

## 1. 環境

- 測試環境：Windows 11、Python 3.12.3、NVIDIA RTX 5060 Ti 16 GB、CUDA 12.8。
- 先安裝符合 GPU 的 torch／torchvision（測試版本：torch 2.11.0.dev20251223+cu128、torchvision 0.25.0.dev20251223+cu128；RTX 50 系列需要 cu128 版），再執行 `pip install -r requirements.txt`。
- 16 GB 顯示卡記憶體就夠。
- 逐位元重現需要支援 bf16 的 GPU。不支援 bf16 的 GPU（例如 Colab T4）會自動改用 fp16，結果會有極小差異。我們在本機模擬過：灰階熱點有 1 片不同；根因句抽樣 48 句中有 9 句換成同類的同義句；偽彩色分數前 1,105 名不變。

## 2. 資料

把官方資料放在專案根目錄：

```
9_16_train_set/train/{EO,IR}/{image,label}
9_16_train_set/make_submission.py      官方格式檢查程式，run_final.py 最後會呼叫
9_30_test_set/test/{EO,IR}/image
```

## 3. 權重

1. 下載本隊訓練的權重（約 10 GB，https://huggingface.co/ching0206/aicup2026_solar_team_11699），放到 `work/`、保留目錄結構：
   ```bash
   hf download ching0206/aicup2026_solar_team_11699 --local-dir work
   ```
2. 執行 `python tools/check_weights.py` 校驗，全部 OK 再繼續。
3. 執行 `python tools/download_models.py` 下載第三方模型：
   - 兩個 VLM 依固定版本下載到 `work/pretrained/vlm/`，約 23 GB。
   - bert-base-chinese 和 timm 的預訓練權重下載到 Hugging Face 快取。工具會檢查這些模型目前的 `main` 版本是否和我們用的相同。
   - 如果 `google/gemma-4-E4B-it` 要求登入，請先在 Hugging Face 同意它的使用條款，再執行 `hf auth login`。

| 用途 | 檔案（`work/` 之下） |
|---|---|
| 面板分割 | `runs/seg_EO/weights/best.pt`（YOLO11s）、`runs/seg_IR_m_full/weights/best.pt`（YOLO11m） |
| V1 分割器（後處理 gray_v1） | `runs/seg_IR2c/weights/best.pt` |
| EO 裂紋分類 | `cls_EO.pt` |
| IR 熱點分類 | `cls_IR_{dinoQ,rctx,hctx,lgq,lgx}{0,1,2}_full.pt`（15 個） |
| 色盤 | `ironbow_lut.npy` |
| 外觀類型（後處理 add_types） | `types_k8.npz`（PCA＋k-means 參數）；特徵來自 timm 預訓練的 DINOv2-B reg4，不微調 |
| 根因文字 LoRA | `reason_lora_c15os/`（底模型 `pretrained/vlm/Qwen3-VL-4B-Instruct`） |
| VLM（由 `tools/download_models.py` 下載） | `pretrained/vlm/Qwen3-VL-4B-Instruct`、`pretrained/vlm/gemma-4-E4B-it` |

大部分權重旁邊附有 `*.train.json`，記錄產生它的訓練指令。

## 4. 產生提交檔

```bash
python run_final.py            # → submissions/final.json、submissions/final.manifest.json，最後跑官方格式檢查
python run_final.py --verify   # 另外把每一步的 md5 和我們產生最終提交檔時的值比對，逐步印出 OK
```

- 每一步會印出改動數和輸出的 md5。最後一步 seq_trim 之後應為 `ef8c2870`，對照檔是 `docs/final.manifest.json`。
- 時間（RTX 5060 Ti 16 GB）：
  - 從零跑完約 5.8 小時，其中 IR 分類約 2.7 小時、EO 反向渲染約 35 分鐘、1,262 句根因生成約 82 分鐘、seq_trim 約 15 分鐘。
  - 有快取時約 35 分鐘。
- 快取：每個階段的結果依「設定、權重的 sha256、上游結果、程式碼、套件版本」的雜湊存在 `work/cache/`。任何一項改變都會重算，不會誤用舊結果。
- 15 個 IR 分類器依 GPU 記憶體分批載入。分類期間 PyTorch 最多使用顯示卡記憶體的 80%。

## 5. 從頭訓練

```bash
python run_train.py --config configs/train_final.yaml   # 約 17 小時（RTX 5060 Ti）
python run_final.py
```

- 訓練包含：
  - 3 個分割器和 V1 分割器。
  - EO 裂紋分類器。
  - IR 分類器的 7 個世代。前兩代是挑偽標籤的老師，後五代共 15 個模型用於推論。
  - 外觀類型參數，以及根因文字的 LoRA。
- 偽標籤由 `src/pseudo_label.py` 從測試 IR 面板自動挑選（兩輪：400＋50、600＋60 片正例，每輪加 1 萬片負例），不經人工。
- 每個輸出旁邊的 `.train.json` 記錄產生它的指令。如果輸出已經存在、記錄卻和設定不同，程式會停下來，不會沿用。`--dry_run` 會列出各階段與狀態。
- GPU 訓練有非確定性，重訓出的權重和提供的不會逐位元相同。我們曾用相同設定重訓當時的 6 個 IR 分類器一次：Public 總分 0.8896，提供的權重是 0.8920。提交檔一律由提供的權重產生。

## 6. 方法摘要

### 模型推論（`src/pipeline.py`）

| 步驟 | 做法 | 程式 |
|---|---|---|
| IR 色盤 | 測試 IR 有 200 張是 ironbow 偽彩色，訓練 IR 全是灰階。以 1-D SOM 從測試偽彩色影像擬合色盤，反查成灰階後再進模型 | `ir_palette.py` |
| 面板分割 | YOLO11-seg，所有 GT 多邊形當成同一類「panel」。EO：YOLO11s（訓練切分，1280 px）。IR：YOLO11m（訓練＋驗證，960 px） | `prep_yolo.py`、`train_yolo.py` |
| EO 裂紋分類 | 每片面板裁成正方形（四周加 20%），ConvNeXt-T 判 crack，四向翻轉平均，門檻 0.5 | `prep_crops.py`、`train_cls.py` |
| IR 熱點分類 | 15 個模型的分數取平均，同樣四向翻轉：DINOv2-B reg4 9 個（裁切加 20%、252 px；加 50%、252 px；加 50%、448 px），DINOv2-L reg4 6 個（加 20%、加 50%），每種 3 個種子 | `train_cls.py`、`predict.py` |
| IR 偽標籤 | 測試 IR 面板中分數最高的當 hotspot、最低的當正常，加入訓練，共兩輪（第 5 節） | `pseudo_label.py` |
| 數量 | 偽彩色 IR 取分數最高的 1,105 片、灰階 IR 取 140 片為 hotspot | `pipeline.py` |
| 灰階熱點篩選 | 兩個零樣本 VLM（Qwen3-VL-4B、Gemma-4-E4B）對灰階的 140 片回答「這片面板有沒有熱點」，排名平均後保留前 40 片，其餘改成 solar_panel | `vlm_filter.py` |
| 多邊形貼齊 | 影像的黑色背景就是 GT 多邊形以外的區域。預測先裁到非黑區，再補滿附近沒被佔用的非黑像素 | `snap.py` |
| 反向渲染 | 黑色背景是用 PIL 依截斷成整數的 GT 頂點填出來的，所以遮罩由整數頂點決定。對每張圖擬合整數頂點，使填色結果和遮罩一致，再加回固定的小數偏移（IR 1/3 px、熱點面板 0.45 px、EO 0.5 px），IR 多邊形再往外擴 0.1–0.15 px | `ir_render.py` |

### 規則後處理（`src/postprocess.py`，由 `run_final.py` 依序呼叫）

每一步都是對模型輸出和影像內容的固定規則，不指定任何影像或物件。warm_pair、merge 各執行兩次。

| 步驟 | 規則 | 改動 |
|---|---|---|
| gray_v1 | 灰階候選（分類器前 140 名）中 VLM 沒保留的面板：15 模型平均 ≥ 0.5，且 V1 ≥ 0.5 → hotspot。V1 是只用訓練集 IR 訓練的整張圖兩類分割器 | 7 |
| overexposed | 過曝的偽彩色圖（面板灰階中位數 ≥ 210）分數普遍偏低：偽彩色排名 1,105–1,599 的面板 → hotspot | 23 |
| gray_pair | 灰階幀只有一片 hotspot 時，最熱的另一片若在分類器前 140 名 → hotspot。訓練集的旁路二極體熱點都是一幀中最熱的兩片 | 6 |
| warm_pair | 沒有 hotspot 的灰階幀：最熱兩片都在前 140 名 → hotspot；否則最熱一片在前 140 名且明顯比第二熱的熱 → hotspot | 17＋12 |
| merge | 偽彩色 IR 中被分割器切下的小塊（多在 DJI 方框標記附近），和鄰片的凸包是面板大小的矩形時合併 | 19＋16 |
| palette_crack | IR 是偽彩色的影格，EO 不輸出 crack | 8 |
| crack_views | 某片 EO 面板若能對位到別張影像裡判為 crack 的同一片面板（SIFT＋RANSAC 單應性 ≥ 50 個一致點、映射後 IoU ≥ 0.8），也改成 crack | 3 |
| gray_split | 面板極小（多邊形中位面積 < 1,500 px²）的灰階 IR：把分割器合成一框的相貼面板依透視網格切開，補上沒被蓋到的格子 | 151 框 → 447 片 |
| gray_fill | gray_split 處理不了的陣列：以網格補齊沒有自己框的格子 | 刪 96 框、補 216 格 |
| right_trim | 偽彩色熱點中，畫面右半分數最低的 25 片 → solar_panel | 25 |
| add_types | 門檻下的偽彩色面板，依「分數、是否在右半、外觀類型」的校準模型取前 40 片 → hotspot | 40 |
| uniform_bright | 整片模組均勻偏亮的灰階熱點 → solar_panel（訓練集這種模組有 494 個，沒有一個標成熱點） | 10 |
| reasons | 每個 crack／hotspot 的根因句由 VLM 依影像生成（下一節） | 1,262 句 |
| sp_noov | IR 相鄰 solar_panel 之間的重疊帶，沿歐氏中線切開 | 22,740 |
| geom3 | 相鄰 hotspot 的重疊切開；黑底以外沒被蓋到的非黑區用低信心分割框補回；EO 外露邊外擴 0.10 px | 36,369 |
| eo_split | EO 合併框依最近的完整面板切成透視網格，切線對齊亮的鋁框條 | 116 框 → 285 片 |
| eo_bar | L 形、階梯形的 EO 合併框沿框內的鋁框條切開 | 15 框 → 59 片 |
| eo_islands | 沒有任何預測蓋到的 EO 非黑區補上面板 | 44 片 |
| tiny_split | 極小面板灰階 IR 殘留的合併框，用同樣的網格切開 | 8 框 → 21 片 |
| eo_residual | 前面留下的 EO 合併框：網格誤差放寬到 0.45；比整張圖的完整面板和最近 6 個鄰框都大 1.6 倍的深色框，沿鋁框條切開 | 56 框 → 208 片 |
| seq_trim | 拍到同一地點的偽彩色影格（EO SIFT＋RANSAC 配對、IR 正規化互相關對位）連成群，最大一群標註得比分數預期少；依固定校準模型取該群機率最低的 15 片熱點 → solar_panel，多邊形不動 | 15 |

改動欄是該步驟改變的物件數。每一步的改動數和輸出 md5 都記錄在 manifest。

### 根因文字（`src/reason_vlm.py`）

- 模型：Qwen3-VL-4B-Instruct 加 LoRA（r 16，語言模型的注意力與 MLP 投影層，視覺編碼器凍結）。用訓練集全部 796 筆異常的標註理由句訓練 2 個 epoch，二極體類過採樣 4 倍。
- 輸入：
  - EO 裂紋：看裂紋裁切。
  - IR 熱點：看三張圖。第一張是熱點裁切（偽彩色先轉回灰階）；第二張是加寬 1.5 倍、用紅框標出該片的脈絡裁切；第三張是同一畫面 EO 偵測到的最大裂紋（若有）。
- 解碼：beam search 取 8 句候選，再用 MBR 選出和其他 7 句平均 BERTScore 最高的一句（BERTScore 設定同官方 kit）。結果是確定性的。

## 7. 外部資源與授權

| 資源 | 用途 | 版本（Hugging Face commit） | 授權 |
|---|---|---|---|
| Ultralytics YOLO11s-seg、YOLO11m-seg 預訓練權重 | 面板分割、V1（訓練起點） | ultralytics 8.4.177 | AGPL-3.0 |
| DINOv2 ViT-B/14 reg4（timm `vit_base_patch14_reg4_dinov2.lvd142m`） | IR 熱點分類；外觀類型特徵 | `3b06466a` | Apache-2.0 |
| DINOv2 ViT-L/14 reg4（timm `vit_large_patch14_reg4_dinov2.lvd142m`） | IR 熱點分類 | `f3c408e7` | Apache-2.0 |
| ConvNeXt-T（timm `convnext_tiny.fb_in22k_ft_in1k`） | EO 裂紋分類 | `bc48a87f` | MIT |
| Qwen3-VL-4B-Instruct（`Qwen/Qwen3-VL-4B-Instruct`） | 灰階熱點零樣本篩選；根因文字的底模型 | `ebb281ec` | Apache-2.0 |
| Gemma-4-E4B-it（`google/gemma-4-E4B-it`） | 灰階熱點零樣本篩選 | `ee0ef602` | Apache-2.0 |
| bert-base-chinese（經 bert-score 0.3.13） | 根因文字的 MBR 解碼 | `8f23c25b` | Apache-2.0 |

## 不包含的內容

- 官方競賽資料：不可散布，請依第 2 節自行放置。
- 偽標籤裁切圖：由測試影像裁出，`run_train.py` 會重新產生。
- 實驗用的設定檔和探索程式：與重現最終提交檔無關。
