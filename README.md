# CNN 垃圾圖像分類

用 TensorFlow / Keras 從零訓練卷積神經網路（CNN），把垃圾圖片分成廚餘垃圾、其他垃圾、可回收垃圾與有害垃圾四類。內容涵蓋資料收集、預處理、訓練、評估，以及單張圖片與攝影機辨識。

流程與網路結構參考 CSDN 文章[《项目实战解析：基于深度学习搭建卷积神经网络模型算法，实现图像识别分类》](https://oneisall.blog.csdn.net/article/details/125029992)。原文使用 TensorFlow 1.x，本專案以 TensorFlow 2 重寫，差異列在[與原文的差異](#與原文的差異)。

## 成果

測試集共 480 張（每類 120 張），整體準確率 **77.1%**。

| 類別 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| 廚餘垃圾 Kitchen Waste | 0.863 | 0.842 | 0.852 |
| 其他垃圾 Other rubbish | 0.729 | 0.808 | 0.767 |
| 可回收垃圾 Recyclable waste | 0.623 | 0.675 | 0.648 |
| 有害垃圾 Toxic waste | 0.910 | 0.758 | 0.827 |

![混淆矩陣](results/confusion_matrix.png)

可回收垃圾表現最差。這一類混合了紙箱、玻璃、金屬、紙類與塑膠，外觀差異大，最常被誤判成其他垃圾（26 張）。

### 資料量的影響

原文每類使用 200 張。以相同的網路與超參數，只改變每類張數：

| 每類張數 | 訓練 / 驗證 / 測試 | 測試準確率 |
| ---: | --- | ---: |
| 200 | 560 / 120 / 120 | 63.3% |
| 800 | 2240 / 480 / 480 | 77.1% |

兩次的測試集不同，200 張那組的測試集也只有 120 張，因此數字只能看出趨勢，不是嚴格對照。200 張的紀錄放在 [`results/per_class_200`](results/per_class_200)。

### 訓練曲線

![訓練曲線](results/training_curves.png)

訓練在第 50 輪早停，採用驗證損失最低的第 35 輪權重。

### 預測範例

每類取測試集的前四張，沒有挑選結果。✓ 為答對，✗ 為答錯，百分比是模型給出的機率。

![預測範例](results/predictions.png)

`predict.py` 的輸出：

| 廚餘垃圾 | 可回收垃圾 |
| :---: | :---: |
| ![廚餘垃圾辨識結果](results/predict_kitchen.jpg) | ![可回收垃圾辨識結果](results/predict_recyclable.jpg) |

## 流程

```mermaid
flowchart LR
    A[下載資料集] --> B[重新命名並縮放為 200×200]
    B --> C[產生 train.csv]
    C --> D[訓練 CNN]
    D --> E[評估]
    D --> F[圖片／攝影機辨識]
```

| 步驟 | 檔案 | 說明 |
| --- | --- | --- |
| 1 | `download_dataset.py` | 下載圖片並整理成四類，排除壞檔與重複圖片 |
| 2 | `preprocess.py` | 命名為 `類別-序號.jpg`、縮放為 200×200，產生含 one-hot 標籤的 CSV |
| 3 | `model.py`、`train.py` | 定義並訓練 CNN |
| 4 | `evaluate.py`、`predict.py` | 評估模型、辨識新圖片 |

`config.py` 放路徑與類別設定，`image_utils.py` 處理影像讀寫，`dataset.py` 載入訓練資料。

## 安裝

開發環境為 Windows 11、Python 3.11、TensorFlow 2.22。

```powershell
git clone https://github.com/zNxu1co/CNN-Image-Classification.git
cd CNN-Image-Classification
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 使用方式

### 直接辨識

儲存庫已附訓練好的模型 `models/garbage_cnn.keras`，不必重新訓練。

```powershell
python predict.py --image 圖片.jpg
python predict.py --image 圖片.jpg --output 結果.jpg
python predict.py --video
```

`--video` 使用攝影機即時辨識，按 Esc 離開。最高機率低於 0.5 時顯示無法辨識。

### 重新訓練

```powershell
python download_dataset.py
python preprocess.py
python train.py
python evaluate.py
```

在 Ryzen 7 7700 上只用 CPU，訓練 50 輪約需 33 分鐘。TensorFlow 2.11 起不支援 Windows 原生 GPU，需要 GPU 時請改用 WSL2 或 Linux。

要使用原文的資料規模，執行 `python download_dataset.py --per-class 200`。

要用 TensorBoard 觀察訓練，執行 `python train.py --tensorboard C:\tblogs`。Windows 上這個路徑不可含中文，否則 TensorFlow 會寫入失敗。

### 測試

```powershell
python -m pytest
```

## 模型結構

輸入為 200×200 的 RGB 圖片，共 958,852 個參數。

| 區塊 | 內容 |
| --- | --- |
| 資料增強 | 水平翻轉、旋轉、縮放（只在訓練時作用） |
| 卷積 1、2 | Conv 3×3×64 → MaxPool → BatchNorm → Dropout 0.25 |
| 卷積 3 | Conv 3×3×64 → MaxPool → BatchNorm |
| 卷積 4 | Conv 3×3×32 → MaxPool → BatchNorm → Flatten（3200） |
| 全連接 1 | Dense 256 → BatchNorm → Dropout 0.5 |
| 全連接 2、3 | Dense 128、Dense 64，各接 Dropout 0.5 |
| 全連接 4 | Dense 32 |
| 輸出 | Dense 4 → Softmax |

最佳化器為 Adam，初始學習率 3e-4，批次大小 16；驗證損失停滯時學習率減半，連續 15 輪沒有改善就停止。

## 資料集

原文的資料集放在 CSDN，無法用程式直接下載，因此改用 Hugging Face 上的 [omasteam/waste-garbage-management-dataset](https://huggingface.co/datasets/omasteam/waste-garbage-management-dataset)（標示為 MIT 授權，作者 Suman Kunwar），並對應到四類：

| 本專案類別 | 來源類別 |
| --- | --- |
| 廚餘垃圾 | biological |
| 其他垃圾 | trash |
| 可回收垃圾 | cardboard、glass、metal、paper、plastic（各取相同張數） |
| 有害垃圾 | battery |

每類 800 張，依 70 / 15 / 15 分層切成訓練、驗證與測試集。圖片不放在儲存庫中，由 `download_dataset.py` 從固定版本下載。上方範例圖的圖片來自這個資料集，權利屬原權利人。

## 與原文的差異

- 改用 TensorFlow 2 的 Keras API；原文的 `tf.placeholder`、`tf.layers` 在新版已無法直接使用。
- 輸出由 5 類改為 4 類，與實際類別數一致。無法辨識的情況改用機率門檻判斷。
- 原文呼叫 `dropout` 與 `batch_normalization` 時沒有傳入 `training=True`，Dropout 不會作用，BatchNorm 也停在推論模式。本專案兩者在訓練時都會生效。
- 新增資料增強、獨立的驗證集、早停與學習率調整。
- 預處理保留原始圖片，不直接改名或刪除來源檔案。
- 影像讀寫支援含中文的路徑；`cv2.imread` 在 Windows 上無法處理。

## 限制

- 有害垃圾只有電池，沒有燈管、藥品等物品，模型無法代表完整的有害垃圾分類。
- 其他垃圾有不少照片拍攝於柏油路面，模型可能部分依賴背景判斷。
- 分類標準各地不同，結果不能當作實際丟棄垃圾的依據。
