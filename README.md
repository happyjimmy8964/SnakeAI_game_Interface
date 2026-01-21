# 貪食蛇 AI 專案 (Snake AI Project)

本專案是一個基於 Python 的貪食蛇遊戲，實現了多種 AI 代理人，包括一個可以從頭開始訓練的深度強化學習（DQN）模型。

## 檔案說明 (File Descriptions)

*   `snakeGameProj.py`: 遊戲主程式。用於啟動遊戲、顯示選單，並讓玩家或 AI 進行對戰。
*   `snake_ai.py`: DQN 模型訓練程式。這是訓練 AI 大腦的進入點，它會與 `snake_env.py` 互動來進行學習。
*   `snake_agent.py`: AI 代理人。定義了 DQN 神經網路 (`Linear_QNet`)、訓練器 (`QTrainer`) 以及代理人 (`Agent`) 的行為，包含記憶與決策邏輯。
*   `snake_env.py`: 遊戲環境。為 `snake_ai.py` 提供一個簡化的遊戲環境，用於加速模型訓練。

## 使用方式 (Usage)

### 1. 訓練 AI 模型 (`snake_ai.py`)

訓練 AI 的主要檔案是 `snake_ai.py`。這個腳本會訓練一個 DQN 模型，並將成果儲存起來。

#### 開始訓練

在您的終端機中執行以下指令來開始訓練：

```bash
python snake_ai.py
```

訓練過程中，AI 會不斷進行遊戲來學習最佳策略。當 AI 打破自身最高分紀錄時，模型權重會被自動儲存到 `model/model.pth` 檔案中。

#### 顯示訓練畫面 (可選)

預設情況下，為了最大化訓練效率，訓練過程是不會顯示遊戲畫面的。如果您想即時觀察 AI 的學習進度，可以透過修改 `snake_ai.py` 檔案的最後一行來開啟顯示功能。

```python
# 在 snake_ai.py 的檔案結尾找到這段程式碼
if __name__ == '__main__':
    # 將 display 的值從 False 改為 True
    train(display=True)
```

> **注意**：開啟畫面顯示會佔用計算資源，可能導致訓練速度變慢。

### 2. 進行遊戲 (`snakeGameProj.py`)

當您透過 `snake_ai.py` 訓練並生成了 `model.pth` 檔案後，就可以執行主遊戲程式來與 AI 對戰。

#### 啟動遊戲

執行以下指令以啟動遊戲主選單：

```bash
python snakeGameProj.py
```

#### 選擇 AI 模式

在遊戲選單中，您可以為左側或右側的玩家選擇不同的 AI 控制模式。

*   **DQN 強化學習**:
    選擇此模式後，程式會自動載入 `model/model.pth` 檔案。蛇的行為將完全由您訓練好的神經網路模型來控制。

*   **其他兩種 AI**:
    除了 DQN 之外，專案還內建了另外兩種基於演算法的 AI，您可以在選單中選擇它們進行對戰或觀察：
    1.  **BFS 搜尋 (BfsSearchAI)**: 使用廣度優先搜尋演算法來尋找通往食物的最短路徑，並具備預判與避開死路的能力，是一種非常強大的傳統 AI。
    2.  **貪婪演算法 (GreedyAI)**: 一種較為基礎的 AI，它的策略很簡單：永遠朝著離食物最近的方向移動。