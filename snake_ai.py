import numpy as np
import os
import torch
from snake_env import Game
from snake_agent import Agent
from helper import plot

def train(display=True):
    plot_scores = []
    plot_mean_scores = []
    record = 0
    total_step = 0
    game = Game(display_game=display)
    agent = Agent(game.nS,game.nA)
    state_new = game.get_state()

    # 檢查是否有舊模型，若有則載入繼續訓練，避免覆蓋
    if os.path.exists('./model/model.pth'):
        agent.trainer.model.load_state_dict(torch.load('./model/model.pth'))
        print("已載入現有模型，繼續訓練...")

    while True:
        state_old = state_new
        final_move = agent.get_action(state_old,agent.n_game)
        reward, done, score = game.play_step(final_move)
        state_new = game.get_state()

        # 1. 訓練短期記憶 (Short Memory): 每一步都學習
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        agent.remember(state_old, final_move, reward, state_new, done)
        total_step += 1

        if done:
            game.reset()
            agent.n_game += 1
            
            # 2. 訓練長期記憶 (Long Memory): 遊戲結束後進行經驗回放
            agent.train_long_memory(batch_size=1000)
            # 更新目標網路
            agent.trainer.copy_model()

            if score > record:
                record = score
                agent.trainer.model.save()
            print('Game', agent.n_game, 'Score', score, 'Record:', record)
            plot_scores.append(score)
            mean_scores = np.mean(plot_scores[-10:])
            plot_mean_scores.append(mean_scores)
            plot(plot_scores, plot_mean_scores)

if __name__ == '__main__':
    train(display=False)