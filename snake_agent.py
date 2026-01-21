import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import numpy as np
import os

class Linear_QNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x

    def save(self, file_name='model.pth'):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)


class QTrainer:
    def __init__(self, lr, gamma,input_dim, hidden_dim, output_dim):
        self.gamma = gamma
        self.hidden_size = hidden_dim
        self.model = Linear_QNet(input_dim, self.hidden_size, output_dim)
        self.target_model = Linear_QNet(input_dim, self.hidden_size,output_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.copy_model()

    def copy_model(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def train_step(self, state, action, reward, next_state, done):
        state = torch.tensor(state, dtype=torch.float)
        next_state = torch.tensor(next_state, dtype=torch.float)
        action = torch.tensor(action, dtype=torch.long)
        action = torch.unsqueeze(action, -1)
        reward = torch.tensor(reward, dtype=torch.float)
        done = torch.tensor(done, dtype=torch.long)

        Q_value = self.model(state).gather(-1, action).squeeze()
        Q_value_next = self.target_model(next_state).detach().max(-1)[0]
        target =  (reward + self.gamma * Q_value_next * (1 - done)).squeeze()

        self.optimizer.zero_grad()
        loss = self.criterion(Q_value,target)
        loss.backward()
        self.optimizer.step()

class Agent:
    def __init__(self,nS,nA,max_explore=1000, gamma = 0.98,
                max_memory=100000, lr=0.0003, hidden_dim=256):
        self.max_explore = max_explore 
        self.memory = deque(maxlen=max_memory) 
        self.nS = nS
        self.nA = nA
        self.n_game = 0
        self.trainer = QTrainer(lr, gamma, self.nS, hidden_dim, self.nA)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done)) 

    # def train_long_memory(self,batch_size):
    #     if len(self.memory) > batch_size:
    #         mini_sample = random.sample(self.memory, batch_size) # list of tuples
    #     else:
    #         mini_sample = self.memory
    #     states, actions, rewards, next_states, dones = zip(*mini_sample)
    #     states = np.array(states)
    #     next_states = np.array(next_states)
    #     self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_long_memory(self, batch_size, repeat=10): # 新增 repeat 參數
        for _ in range(repeat): # 讓 GPU 連續運算多次
            if len(self.memory) > batch_size:
                mini_sample = random.sample(self.memory, batch_size)
            else:
                mini_sample = self.memory
        
            states, actions, rewards, next_states, dones = zip(*mini_sample)
            self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)


    def get_action(self, state, n_game, explore=True):
        with torch.no_grad():
            state = torch.tensor(state, dtype=torch.float)
            prediction = self.trainer.model(state).numpy().squeeze()
        epsilon = self.max_explore - n_game
        if explore and random.randint(0, self.max_explore) < epsilon:
            prob = np.exp(prediction)/np.exp(prediction).sum()
            final_move = np.random.choice(len(prob), p=prob)
        else:
            final_move = prediction.argmax()
        return final_move

    # def get_action(self, state, n_game, explore=True):
    #     # 1. 換成強力的指數遞減 Epsilon
    #     # 載入舊模型建議從 0.9 開始 (0.995 衰減)，最低到 0.01
    #     epsilon = max(0.01, 0.9 * (0.995 ** n_game))
        
    #     # 2. 判斷是否探索
    #     if explore and random.random() < epsilon:
    #         # 真正隨機探索 (0: 直行, 1: 右轉, 2: 左轉)
    #         final_move = random.randint(0, 2)
    #     else:
    #         # 預測階段：使用 torch.no_grad() 提速並防止錯誤
    #         with torch.no_grad():
    #             state_tensor = torch.tensor(state, dtype=torch.float)
    #             # 確保維度正確 (DQN 常用 batch 維度)
    #             if state_tensor.ndimension() == 1:
    #                 state_tensor = state_tensor.unsqueeze(0)
                
    #             prediction = self.trainer.model(state_tensor)
    #             final_move = torch.argmax(prediction).item()
                
    #     return final_move


    # def get_action(self, state, n_game, explore=True):
    #     # 1. 轉換 Tensor 並確保不記錄梯度
    #     state = torch.as_tensor(state, dtype=torch.float)
        
    #     with torch.no_grad(): # <-- 這裡包裹住模型預測
    #         prediction = self.trainer.model(state).squeeze()
    #         # 注意：此時 prediction 還是一個 Tensor

    #     # 如果不探索，直接拿最大值 (item 轉成 Python int)
    #     if not explore:
    #         return prediction.argmax().item()

    #     epsilon = 0.1 

    #     # 決定是否探索
    #     if random.random() < epsilon:
    #         # 探索：使用 PyTorch 內建 Softmax
    #         prob = torch.softmax(prediction, dim=0)
    #         # multinomial 會根據機率分佈進行抽樣
    #         final_move = torch.multinomial(prob, num_samples=1).item()
    #     else:
    #         # 利用：取最大值
    #         final_move = prediction.argmax().item()
        
    #     return final_move
