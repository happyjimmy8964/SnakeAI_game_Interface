'''
Function:
    AI貪吃蛇 - 玩家 vs AI (OOP版 + 選單系統)
Author:
    Charles (原) + Grok (改版) + Gemini (OOP Refactor)
'''
import sys
import random
import pygame
import pygame_menu
import json
import os
import torch
import numpy as np
from snake_agent import Linear_QNet
from abc import ABC, abstractmethod
import time

# --- 全域常數設定 ---
HALF_WIDTH = 400
SEPARATOR_WIDTH = 20
SCREENWIDTH = HALF_WIDTH * 2 + SEPARATOR_WIDTH
SCREENHEIGHT = 500
FPS = 20
CELLSIZE = 20
MATRIX_W = int(HALF_WIDTH / CELLSIZE)
MATRIX_H = int(SCREENHEIGHT / CELLSIZE)
MATRIX_SIZE = MATRIX_W * MATRIX_H
BGCOLOR = (0, 0, 0)

# 錯誤碼與地圖標記
ERR = -404
FOODNUM = 0
SPACENUM = (MATRIX_W + 1) * (MATRIX_H + 1)
SNAKENUM = 2 * SPACENUM

# 方向字典
MOVEDIRECTIONS = {
    'left': -1,
    'right': 1,
    'up': -MATRIX_W,
    'down': MATRIX_W
}

# --- 基礎實體類別 ---

class Snake:
    '''蛇的實體，負責管理身體座標與移動'''
    def __init__(self, start_x, start_y, offset_x=0, color=(0, 80, 255)):
        self.start_pos = (start_x, start_y)
        self.offset_x = offset_x
        self.head_color = color
        self.body_color = (0, 155, 0)
        self.reset()

    def reset(self):
        sx, sy = self.start_pos
        # 身體座標列表，index 0 為蛇頭
        self.body = [
            {'x': sx, 'y': sy},
            {'x': sx - 1, 'y': sy},
            {'x': sx - 2, 'y': sy}
        ]
        self.direction = 'right'

    @property
    def head(self):
        return self.body[0]

    def move(self, direction, grow=False):
        '''根據方向移動蛇，grow=True 代表吃到食物不縮短尾巴'''
        self.direction = direction
        current_head = self.head
        new_head = current_head.copy()

        if direction == 'up':
            new_head['y'] -= 1
        elif direction == 'down':
            new_head['y'] += 1
        elif direction == 'left':
            new_head['x'] -= 1
        elif direction == 'right':
            new_head['x'] += 1

        self.body.insert(0, new_head)
        if not grow:
            self.body.pop()

    def check_collision(self, walls=None):
        '''檢查是否撞牆、撞自己或撞障礙物'''
        h = self.head
        # 撞邊界
        if not (0 <= h['x'] < MATRIX_W and 0 <= h['y'] < MATRIX_H):
            return True
        # 撞自己
        if h in self.body[1:]:
            return True
        # 撞障礙物 (牆壁)
        if walls and h in walls:
            return True
        return False

    def draw(self, surface):
        for i, coord in enumerate(self.body):
            x = coord['x'] * CELLSIZE + self.offset_x
            y = coord['y'] * CELLSIZE
            rect = pygame.Rect(x, y, CELLSIZE, CELLSIZE)
            inner = pygame.Rect(x + 4, y + 4, CELLSIZE - 8, CELLSIZE - 8)
            if i == 0: # 頭
                pygame.draw.rect(surface, self.head_color, rect)
                pygame.draw.rect(surface, self.head_color, inner)
            else: # 身體
                pygame.draw.rect(surface, self.body_color, rect)
                pygame.draw.rect(surface, (0, 255, 0), inner)

class Food:
    '''食物實體'''
    def __init__(self, offset_x=0):
        self.coord = {'x': 0, 'y': 0}
        self.offset_x = offset_x

    def spawn(self, snake_body, walls=None):
        '''在蛇身以外的地方生成食物'''
        while True:
            self.coord = {'x': random.randint(0, MATRIX_W - 1), 'y': random.randint(0, MATRIX_H - 1)}
            if self.coord not in snake_body and (not walls or self.coord not in walls):
                break

    def draw(self, surface):
        x = self.coord['x'] * CELLSIZE + self.offset_x
        y = self.coord['y'] * CELLSIZE
        pygame.draw.rect(surface, (255, 0, 0), (x, y, CELLSIZE, CELLSIZE))

class Bomb:
    '''炸彈實體 - 碰到會扣分'''
    def __init__(self, offset_x=0):
        self.coords = []  # 炸彈列表，可以有多個
        self.offset_x = offset_x
        self.bomb_count = 3  # 地圖上的炸彈數量

    def spawn(self, snake_body, food_coord):
        '''隨機生成炸彈，避免在蛇身和食物上'''
        self.coords = []
        for _ in range(self.bomb_count):
            while True:
                bomb_pos = {'x': random.randint(0, MATRIX_W - 1), 'y': random.randint(0, MATRIX_H - 1)}
                if bomb_pos not in snake_body and bomb_pos != food_coord and bomb_pos not in self.coords:
                    self.coords.append(bomb_pos)
                    break

    def draw(self, surface):
        for coord in self.coords:
            x = coord['x'] * CELLSIZE + self.offset_x
            y = coord['y'] * CELLSIZE
            # 繪製紫色的炸彈
            pygame.draw.rect(surface, (255, 0, 255), (x, y, CELLSIZE, CELLSIZE))
            # 繪製中心點
            pygame.draw.circle(surface, (255, 255, 0), (x + CELLSIZE // 2, y + CELLSIZE // 2), 3)

# --- AI 大腦架構 ---

class BaseAI(ABC):
    '''所有 AI 的基礎介面'''
    @abstractmethod
    def get_next_move(self, snake: Snake, food: Food, walls: list = None) -> str:
        pass

class BfsSearchAI(BaseAI):
    '''BFS + 虛擬探路演算法 (原版邏輯)'''
    def get_next_move(self, snake: Snake, food: Food, walls: list = None) -> str:
        self.walls = walls if walls else []
        snake_coords = snake.body[:]
        food_coord = food.coord
        board = [0] * MATRIX_SIZE

        board = self._reset_board(snake_coords, board, food_coord)
        found, board = self._refresh_board(snake_coords, food_coord, board)

        best_move = ERR
        if found:
            best_move = self._find_safe_way(snake_coords, board, food_coord)
        else:
            best_move = self._follow_tail(snake_coords, board, food_coord)

        if best_move == ERR:
            best_move = self._any_possible_move(snake_coords, board, food_coord)

        return best_move

    # --- Helper Functions ---
    def _is_cell_free(self, idx, psnake):
        location_x = idx % MATRIX_W
        location_y = idx // MATRIX_W
        idx_dict = {'x': location_x, 'y': location_y}
        return (idx_dict not in psnake)

    def _is_wall(self, idx):
        if not hasattr(self, 'walls') or not self.walls: return False
        x = idx % MATRIX_W
        y = idx // MATRIX_W
        return {'x': x, 'y': y} in self.walls

    def _reset_board(self, psnake, pboard, pfood):
        temp_board = pboard[:]
        pfood_idx = pfood['x'] + pfood['y'] * MATRIX_W
        for i in range(MATRIX_SIZE):
            if i == pfood_idx:
                temp_board[i] = FOODNUM
            elif self._is_cell_free(i, psnake):
                if self._is_wall(i):
                    temp_board[i] = SNAKENUM
                else:
                    temp_board[i] = SPACENUM
            else:
                temp_board[i] = SNAKENUM
        return temp_board

    def _is_move_possible(self, idx, move_direction):
        flag = False
        if move_direction == 'left':
            if idx % MATRIX_W > 0: flag = True
        elif move_direction == 'right':
            if idx % MATRIX_W < MATRIX_W - 1: flag = True
        elif move_direction == 'up':
            if idx > MATRIX_W - 1: flag = True
        elif move_direction == 'down':
            if idx < MATRIX_SIZE - MATRIX_W: flag = True
        return flag

    def _refresh_board(self, psnake, pfood, pboard):
        temp_board = pboard[:]
        pfood_idx = pfood['x'] + pfood['y'] * MATRIX_W
        queue = []
        queue.append(pfood_idx)
        inqueue = [0] * MATRIX_SIZE
        found = False
        while len(queue) != 0:
            idx = queue.pop(0)
            if inqueue[idx] == 1: continue
            inqueue[idx] = 1
            for move_direction in ['left', 'right', 'up', 'down']:
                if self._is_move_possible(idx, move_direction):
                    if (idx + MOVEDIRECTIONS[move_direction]) == (psnake[0]['x'] + psnake[0]['y'] * MATRIX_W):
                        found = True
                    if temp_board[idx + MOVEDIRECTIONS[move_direction]] < SNAKENUM:
                        if temp_board[idx + MOVEDIRECTIONS[move_direction]] > temp_board[idx] + 1:
                            temp_board[idx + MOVEDIRECTIONS[move_direction]] = temp_board[idx] + 1
                        if inqueue[idx + MOVEDIRECTIONS[move_direction]] == 0:
                            queue.append(idx + MOVEDIRECTIONS[move_direction])
        return (found, temp_board)

    def _choose_shortest_safe_move(self, psnake, pboard):
        best_move = ERR
        min_distance = SNAKENUM
        for move_direction in ['left', 'right', 'up', 'down']:
            idx = psnake[0]['x'] + psnake[0]['y'] * MATRIX_W
            if self._is_move_possible(idx, move_direction) and (pboard[idx + MOVEDIRECTIONS[move_direction]] < min_distance):
                min_distance = pboard[idx + MOVEDIRECTIONS[move_direction]]
                best_move = move_direction
        return best_move

    def _find_snake_head(self, snake_coords, direction):
        if direction == 'up': new_head = {'x': snake_coords[0]['x'], 'y': snake_coords[0]['y'] - 1}
        elif direction == 'down': new_head = {'x': snake_coords[0]['x'], 'y': snake_coords[0]['y'] + 1}
        elif direction == 'left': new_head = {'x': snake_coords[0]['x'] - 1, 'y': snake_coords[0]['y']}
        elif direction == 'right': new_head = {'x': snake_coords[0]['x'] + 1, 'y': snake_coords[0]['y']}
        return new_head

    def _virtual_move(self, psnake, pboard, pfood):
        temp_snake = psnake[:]
        temp_board = pboard[:]
        reset_tboard = self._reset_board(temp_snake, temp_board, pfood)
        temp_board = reset_tboard
        food_eated = False
        while not food_eated:
            refresh_tboard = self._refresh_board(temp_snake, pfood, temp_board)[1]
            temp_board = refresh_tboard
            move_direction = self._choose_shortest_safe_move(temp_snake, temp_board)
            snake_coords = temp_snake[:]
            temp_snake.insert(0, self._find_snake_head(snake_coords, move_direction))
            if temp_snake[0] == pfood:
                reset_tboard = self._reset_board(temp_snake, temp_board, pfood)
                temp_board = reset_tboard
                pfood_idx = pfood['x'] + pfood['y'] * MATRIX_W
                temp_board[pfood_idx] = SNAKENUM
                food_eated = True
            else:
                new_head_idx = temp_snake[0]['x'] + temp_snake[0]['y'] * MATRIX_W
                temp_board[new_head_idx] = SNAKENUM
                end_idx = temp_snake[-1]['x'] + temp_snake[-1]['y'] * MATRIX_W
                temp_board[end_idx] = SPACENUM
                del temp_snake[-1]
        return temp_snake, temp_board

    def _is_tail_inside(self, psnake, pboard, pfood):
        temp_board = pboard[:]
        temp_snake = psnake[:]
        end_idx = temp_snake[-1]['x'] + temp_snake[-1]['y'] * MATRIX_W
        temp_board[end_idx] = FOODNUM
        v_food = temp_snake[-1]
        pfood_idx = pfood['x'] + pfood['y'] * MATRIX_W
        temp_board[pfood_idx] = SNAKENUM
        result, refresh_tboard = self._refresh_board(temp_snake, v_food, temp_board)
        temp_board = refresh_tboard
        for move_direction in ['left', 'right', 'up', 'down']:
            idx = temp_snake[0]['x'] + temp_snake[0]['y'] * MATRIX_W
            end_idx = temp_snake[-1]['x'] + temp_snake[-1]['y'] * MATRIX_W
            if self._is_move_possible(idx, move_direction) and (idx + MOVEDIRECTIONS[move_direction] == end_idx) and (len(temp_snake) > 3):
                result = False
        return result

    def _choose_longest_safe_move(self, psnake, pboard):
        best_move = ERR
        max_distance = -1
        for move_direction in ['left', 'right', 'up', 'down']:
            idx = psnake[0]['x'] + psnake[0]['y'] * MATRIX_W
            if self._is_move_possible(idx, move_direction) and (pboard[idx + MOVEDIRECTIONS[move_direction]] > max_distance) and (pboard[idx + MOVEDIRECTIONS[move_direction]] < SPACENUM):
                max_distance = pboard[idx + MOVEDIRECTIONS[move_direction]]
                best_move = move_direction
        return best_move

    def _follow_tail(self, psnake, pboard, pfood):
        temp_snake = psnake[:]
        temp_board = self._reset_board(temp_snake, pboard, pfood)
        end_idx = temp_snake[-1]['x'] + temp_snake[-1]['y'] * MATRIX_W
        temp_board[end_idx] = FOODNUM
        v_food = temp_snake[-1]
        pfood_idx = pfood['x'] + pfood['y'] * MATRIX_W
        temp_board[pfood_idx] = SNAKENUM
        result, refresh_tboard = self._refresh_board(temp_snake, v_food, temp_board)
        temp_board = refresh_tboard
        temp_board[end_idx] = SNAKENUM
        return self._choose_longest_safe_move(temp_snake, temp_board)

    def _find_safe_way(self, psnake, pboard, pfood):
        safe_move = ERR
        real_snake = psnake[:]
        real_board = pboard[:]
        v_psnake, v_pboard = self._virtual_move(psnake, pboard, pfood)
        if self._is_tail_inside(v_psnake, v_pboard, pfood):
            safe_move = self._choose_shortest_safe_move(real_snake, real_board)
        else:
            safe_move = self._follow_tail(real_snake, real_board, pfood)
        return safe_move

    def _any_possible_move(self, psnake, pboard, pfood):
        best_move = ERR
        reset_board = self._reset_board(psnake, pboard, pfood)
        pboard = reset_board
        result, refresh_board = self._refresh_board(psnake, pfood, pboard)
        pboard = refresh_board
        min_distance = SNAKENUM
        for move_direction in ['left', 'right', 'up', 'down']:
            idx = psnake[0]['x'] + psnake[0]['y'] * MATRIX_W
            if self._is_move_possible(idx, move_direction) and (pboard[idx + MOVEDIRECTIONS[move_direction]] < min_distance):
                min_distance = pboard[idx + MOVEDIRECTIONS[move_direction]]
                best_move = move_direction
        return best_move

class DQN_AI(BaseAI):
    '''DQN 強化學習 AI'''
    def __init__(self, model_path='model/model.pth'):
        self.nS = 20
        self.nA = 3
        self.hidden_dim = 256
        self.model = Linear_QNet(self.nS, self.hidden_dim, self.nA)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path))
            self.model.eval()
            print(f"DQN Model loaded from {model_path}")
        else:
            print(f"Model not found at {model_path}, using random weights.")

    def get_next_move(self, snake: Snake, food: Food, walls: list = None) -> str:
        state = self.get_state(snake, food, walls)
        state_tensor = torch.tensor(state, dtype=torch.float)
        prediction = self.model(state_tensor)
        move_idx = torch.argmax(prediction).item()
        
        # 0: Straight, 1: Right, 2: Left
        clock_wise = ['right', 'down', 'left', 'up']
        try:
            idx = clock_wise.index(snake.direction)
        except ValueError:
            idx = 0
            
        if move_idx == 0: # Straight
            new_dir = clock_wise[idx]
        elif move_idx == 1: # Right
            new_idx = (idx + 1) % 4
            new_dir = clock_wise[new_idx]
        else: # Left
            new_idx = (idx - 1) % 4
            new_dir = clock_wise[new_idx]
            
        return new_dir

    def get_state(self, snake, food, walls=None):
        head = snake.head
        
        # 輔助函式：檢查座標是否為身體
        def is_body(pt):
            return pt in snake.body[1:]
        
        # 輔助函式：檢查座標是否為牆壁
        def is_wall(pt):
            if not (0 <= pt['x'] < MATRIX_W and 0 <= pt['y'] < MATRIX_H):
                return True
            if walls and pt in walls:
                return True
            return False
            
        # 輔助函式：檢查某個方向的射線上是否有身體
        def is_body_in_range(points):
            return any(pt in snake.body[1:] for pt in points)

        # 頭部周圍座標
        pt_l = {'x': head['x'] - 1, 'y': head['y']}
        pt_r = {'x': head['x'] + 1, 'y': head['y']}
        pt_u = {'x': head['x'], 'y': head['y'] - 1}
        pt_d = {'x': head['x'], 'y': head['y'] + 1}
        
        # 射線座標集合 (用於偵測遠處身體)
        pts_l = [{'x': i, 'y': head['y']} for i in range(0, head['x'])]
        pts_r = [{'x': i, 'y': head['y']} for i in range(head['x'] + 1, MATRIX_W)]
        pts_u = [{'x': head['x'], 'y': i} for i in range(0, head['y'])]
        pts_d = [{'x': head['x'], 'y': i} for i in range(head['y'] + 1, MATRIX_H)]

        state = [
            # 1. Immediate Danger (Body) [Right, Left, Up, Down]
            int(is_body(pt_r)), int(is_body(pt_l)), int(is_body(pt_u)), int(is_body(pt_d)),
            
            # 2. Immediate Danger (Wall) [Right, Left, Up, Down]
            int(is_wall(pt_r)), int(is_wall(pt_l)), int(is_wall(pt_u)), int(is_wall(pt_d)),
            
            # 3. Danger Body Ray [Left, Right, Up, Down]
            int(is_body_in_range(pts_l)), int(is_body_in_range(pts_r)), int(is_body_in_range(pts_u)), int(is_body_in_range(pts_d)),
            
            # 4. Direction [Left, Right, Up, Down]
            int(snake.direction == 'left'), int(snake.direction == 'right'), int(snake.direction == 'up'), int(snake.direction == 'down'),
            
            # 5. Food Location [Left, Right, Up, Down]
            int(food.coord['x'] < head['x']), int(food.coord['x'] > head['x']), int(food.coord['y'] < head['y']), int(food.coord['y'] > head['y'])
        ]
        
        return np.array(state, dtype=int)

class GreedyAI(BaseAI):
    '''佔位符 AI - 目前實作為基於距離的貪婪演算法 (Greedy Algorithm)'''
    def get_next_move(self, snake: Snake, food: Food, walls: list = None) -> str:
        '''試圖向食物方向移動，同時避免撞牆、反向與撞到自己'''
        head = snake.head
        food_pos = food.coord
        current_dir = snake.direction
        
        # 定義反向方向
        opposite_dir = {
            'up': 'down',
            'down': 'up',
            'left': 'right',
            'right': 'left'
        }
        # 可能的移動方向（避免反向和撞牆）
        possible_moves = []
        # 檢查各方向是否可行（不反向、不撞牆、不撞自己）
        # 修正：增加檢查是否撞到蛇身 (snake.body)
        body_coords = snake.body[:-1] # 排除尾巴，因為移動後尾巴會收縮

        if ('left' != opposite_dir[current_dir] and head['x'] > 0 and {'x': head['x']-1, 'y': head['y']} not in body_coords and 
            (not walls or {'x': head['x']-1, 'y': head['y']} not in walls)):
            possible_moves.append('left')

        if ('right' != opposite_dir[current_dir] and head['x'] < MATRIX_W - 1 and {'x': head['x']+1, 'y': head['y']} not in body_coords and 
            (not walls or {'x': head['x']+1, 'y': head['y']} not in walls)):
            possible_moves.append('right')
        if ('up' != opposite_dir[current_dir] and head['y'] > 0 and {'x': head['x'], 'y': head['y']-1} not in body_coords and 
            (not walls or {'x': head['x'], 'y': head['y']-1} not in walls)):
            possible_moves.append('up')
        if ('down' != opposite_dir[current_dir] and head['y'] < MATRIX_H - 1 and {'x': head['x'], 'y': head['y']+1} not in body_coords and 
            (not walls or {'x': head['x'], 'y': head['y']+1} not in walls)):
            possible_moves.append('down')
        
        if not possible_moves:
            # 如果沒有安全的移動，隨機選擇
            possible_moves = ['up', 'down', 'left', 'right']
        
        # 優先選擇靠近食物的方向
        best_move = possible_moves[0]
        best_distance = float('inf')
        
        for move in possible_moves:
            # 計算該方向移動後到食物的距離
            test_head = head.copy()
            if move == 'up':
                test_head['y'] -= 1
            elif move == 'down':
                test_head['y'] += 1
            elif move == 'left':
                test_head['x'] -= 1
            elif move == 'right':
                test_head['x'] += 1
            
            distance = abs(test_head['x'] - food_pos['x']) + abs(test_head['y'] - food_pos['y'])
            if distance < best_distance:
                best_distance = distance
                best_move = move
        
        return best_move

# --- 遊戲主控類別 ---

class Game:
    def __init__(self, left_player_type, right_ai_type, env_mode, map_mode, time_limit=None):
        # 初始化 Pygame (假設外部已 init，但這裡再確保一次無妨)
        pygame.init()
        self.screen = pygame.display.set_mode((SCREENWIDTH, SCREENHEIGHT))
        pygame.display.set_caption(f'貪食蛇對戰 - Mode: {left_player_type} vs {right_ai_type}')
        self.clock = pygame.time.Clock()
        
        # 時間倒數設定
        self.time_limit = time_limit  # 秒數，None 表示無時間限制
        self.start_time = time.time()
        
        # 字型設定
        self.font_path = pygame.font.match_font('microsoftjhenghei')
        if not self.font_path:
            self.font_path = pygame.font.match_font('simhei')
        self.font = pygame.font.Font(self.font_path, 24) if self.font_path else pygame.font.SysFont('arial', 24)

        # 地圖設定
        self.map_mode = map_mode
        self.walls = [] # 格式: [{'x': 1, 'y': 1}, ...]
        if self.map_mode == 2:
            # TODO: 這裡未來可以呼叫地圖編輯器或載入地圖檔案
            # 目前先示範隨機生成幾個牆壁作為障礙
            for _ in range(15):
                wx = random.randint(2, MATRIX_W-3)
                wy = random.randint(2, MATRIX_H-3)
                self.walls.append({'x': wx, 'y': wy})
        elif self.map_mode == 3:
            # 匯入客製化地圖
            if os.path.exists('custom_map.json'):
                try:
                    with open('custom_map.json', 'r') as f:
                        self.walls = json.load(f)
                except Exception as e:
                    print(f"讀取地圖失敗: {e}")

        # 初始化實體
        # 確保生成點不與牆壁重疊
        while True:
            start_x = random.randint(5, MATRIX_W - 6)
            start_y = random.randint(5, MATRIX_H - 6)
            
            # 檢查蛇的初始身體 (長度3, 預設向右: head, head-1, head-2) 是否碰到牆壁
            initial_body = [{'x': start_x - i, 'y': start_y} for i in range(3)]
            
            # 檢查是否有任何一節身體在牆壁內
            if not any(part in self.walls for part in initial_body):
                break
        
        # 環境設定
        self.env_mode = env_mode
        
        # 設定顯示名稱
        self.left_name = "左側"
        if left_player_type == 1: self.left_name = "人類"
        elif left_player_type == 2: self.left_name = "BFS 搜尋"
        elif left_player_type == 3: self.left_name = "DQN 強化學習"
        elif left_player_type == 4: self.left_name = "貪婪演算法"

        self.right_name = "右側"
        if right_ai_type == 1: self.right_name = "BFS 搜尋"
        elif right_ai_type == 2: self.right_name = "DQN 強化學習"
        elif right_ai_type == 3: self.right_name = "貪婪演算法"

        # --- 左側 (Player 1 / AI 1) ---
        self.snake_1 = Snake(start_x, start_y, offset_x=0, color=(255, 0, 0))
        self.food_1 = Food(offset_x=0)
        self.food_1.spawn(self.snake_1.body, self.walls)
        self.bomb_1 = self._create_bomb(0, self.snake_1, self.food_1)
        self.bomb_1_hits = 0
        self.agent_1 = self._create_left_agent(left_player_type) # None 代表人類

        # --- 右側 (Player 2 / AI 2) ---
        self.snake_2 = Snake(start_x, start_y, offset_x=HALF_WIDTH + SEPARATOR_WIDTH, color=(0, 80, 255))
        self.food_2 = Food(offset_x=HALF_WIDTH + SEPARATOR_WIDTH)
        self.food_2.spawn(self.snake_2.body, self.walls)
        self.bomb_2 = self._create_bomb(HALF_WIDTH + SEPARATOR_WIDTH, self.snake_2, self.food_2)
        self.bomb_2_hits = 0
        self.agent_2 = self._create_right_agent(right_ai_type)

        # 人類輸入緩衝
        self.human_next_dir = self.snake_1.direction

        self.running = True
        # 改為分別記錄兩個玩家的狀態
        self.game_over_1 = False
        self.game_over_2 = False
        self.end_time_1 = None
        self.end_time_2 = None

    def _create_bomb(self, offset_x, snake, food):
        if self.env_mode == 2:
            bomb = Bomb(offset_x=offset_x)
            bomb.spawn(snake.body, food.coord)
            return bomb
        return None

    def _create_left_agent(self, type_id):
        """根據選單 ID 建立左側 Agent"""
        # 1: 人類 (None), 2: BFS, 3: DQN, 4: Greedy
        if type_id == 1: return None
        if type_id == 2: return BfsSearchAI()
        if type_id == 3: return DQN_AI()
        if type_id == 4: return GreedyAI()
        return None

    def _create_right_agent(self, type_id):
        """根據選單 ID 建立右側 Agent"""
        # 1: BFS, 2: DQN, 3: Greedy
        if type_id == 1: return BfsSearchAI()
        if type_id == 2: return DQN_AI()
        if type_id == 3: return GreedyAI()
        return BfsSearchAI()

    def draw_grid(self, offset_x):
        for x in range(0, HALF_WIDTH, CELLSIZE):
            pygame.draw.line(self.screen, (40, 40, 40), (x + offset_x, 0), (x + offset_x, SCREENHEIGHT))
        for y in range(0, SCREENHEIGHT, CELLSIZE):
            pygame.draw.line(self.screen, (40, 40, 40), (offset_x, y), (offset_x + HALF_WIDTH, y))

    def show_score(self):
        p_score = len(self.snake_1.body) - 3
        a_score = len(self.snake_2.body) - 3
        text = self.font.render(f'{self.left_name}: {p_score} | {self.right_name}: {a_score}', True, (255, 255, 255))
        rect = text.get_rect()
        rect.topright = (SCREENWIDTH - 20, 10)
        self.screen.blit(text, rect)
    
    def show_time(self):
        """顯示剩餘時間或已經過的時間"""
        current_time = time.time() - self.start_time
        
        if self.time_limit is None:
            # 顯示已經過的時間
            elapsed = int(current_time)
            minutes = elapsed // 60
            seconds = elapsed % 60
            time_text = self.font.render(f'時間: {minutes}:{seconds:02d}', True, (0, 255, 255))
        else:
            # 顯示剩餘時間
            remaining = max(0, self.time_limit - int(current_time))
            minutes = remaining // 60
            seconds = remaining % 60
            time_color = (255, 0, 0) if remaining < 10 else (0, 255, 255)
            time_text = self.font.render(f'剩餘: {minutes}:{seconds:02d}', True, time_color)
        
        self.screen.blit(time_text, (10, 10))

    def _draw_overlay(self, offset_x, snake, bomb_hits, end_time):
        '''繪製單邊的遊戲結束遮罩'''
        # 建立半透明遮罩
        overlay = pygame.Surface((HALF_WIDTH, SCREENHEIGHT))
        overlay.set_alpha(180) # 透明度 0-255
        overlay.fill((0, 0, 0))
        self.screen.blit(overlay, (offset_x, 0))

        try:
            title_font = pygame.font.Font(self.font_path, 60)
        except:
            title_font = pygame.font.SysFont('arial', 60)
        
        # 計算該玩家的遊玩時間
        total_time = int(end_time - self.start_time) if end_time else 0
        minutes = total_time // 60
        seconds = total_time % 60
        
        score = len(snake.body) - 3

        # 繪製文字 (相對於 offset_x 的中心)
        center_x = offset_x + HALF_WIDTH // 2
        
        text_over = title_font.render('Game Over', True, (255, 100, 100))
        text_score = self.font.render(f'得分: {score}', True, (255, 255, 255))
        text_bomb = self.font.render(f'炸彈擊中: {bomb_hits}', True, (255, 0, 255))
        text_time = self.font.render(f'存活時間: {minutes}:{seconds:02d}', True, (0, 255, 255))

        self.screen.blit(text_over, text_over.get_rect(center=(center_x, 150)))
        self.screen.blit(text_score, text_score.get_rect(center=(center_x, 220)))
        self.screen.blit(text_bomb, text_bomb.get_rect(center=(center_x, 260)))
        self.screen.blit(text_time, text_time.get_rect(center=(center_x, 300)))

    def show_countdown(self, countdown_num):
        """顯示遊戲開始前的倒數計時"""
        self.screen.fill(BGCOLOR)
        try:
            countdown_font = pygame.font.Font(self.font_path, 150)
        except:
            countdown_font = pygame.font.SysFont('arial', 150)
        
        text = countdown_font.render(str(countdown_num), True, (255, 100, 100))
        rect = text.get_rect(center=(SCREENWIDTH/2, SCREENHEIGHT/2))
        self.screen.blit(text, rect)
        pygame.display.update()

    def _handle_events(self):
        """處理輸入事件"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False # 返回選單
                
                # 只有當左側是人類 (agent_1 is None) 時才處理方向鍵
                if self.agent_1 is None and not self.game_over_1:
                    if event.key in (pygame.K_w, pygame.K_UP): self.human_next_dir = 'up'
                    elif event.key in (pygame.K_s, pygame.K_DOWN): self.human_next_dir = 'down'
                    elif event.key in (pygame.K_a, pygame.K_LEFT): self.human_next_dir = 'left'
                    elif event.key in (pygame.K_d, pygame.K_RIGHT): self.human_next_dir = 'right'

    def _move_entity(self, snake, food, bomb, agent, human_dir=None):
        """統一處理蛇的移動、吃食物、撞炸彈邏輯"""
        next_move = ERR
        
        if agent:
            # AI 決策
            next_move = agent.get_next_move(snake, food, self.walls)
        elif human_dir:
            # 人類決策 (防止反向)
            current_dir = snake.direction
            if human_dir == 'up' and current_dir != 'down': next_move = 'up'
            elif human_dir == 'down' and current_dir != 'up': next_move = 'down'
            elif human_dir == 'left' and current_dir != 'right': next_move = 'left'
            elif human_dir == 'right' and current_dir != 'left': next_move = 'right'
            else: next_move = current_dir # 維持原方向
        
        if next_move != ERR:
            # 預判吃食物
            temp_head = snake.head.copy()
            if next_move == 'up': temp_head['y'] -= 1
            elif next_move == 'down': temp_head['y'] += 1
            elif next_move == 'left': temp_head['x'] -= 1
            elif next_move == 'right': temp_head['x'] += 1
            
            will_eat = (temp_head == food.coord)
            snake.move(next_move, grow=will_eat)
            
            if will_eat:
                if len(snake.body) < MATRIX_SIZE:
                    food.spawn(snake.body, self.walls)
                    if bomb:
                        bomb.spawn(snake.body, food.coord)
            
            # 檢查炸彈碰撞
            hits = 0
            if bomb:
                current_head = snake.head
                for bomb_pos in bomb.coords[:]:
                    if current_head['x'] == bomb_pos['x'] and current_head['y'] == bomb_pos['y']:
                        hits = 1
                        # 扣3分
                        for _ in range(3):
                            if len(snake.body) > 3:
                                snake.body.pop()
                        bomb.coords.remove(bomb_pos)
                        break
            return hits
        return 0

    def _update(self):
        """更新遊戲狀態"""
        # 檢查時間
        if self.time_limit is not None:
            elapsed = time.time() - self.start_time
            if elapsed >= self.time_limit:
                # 時間到，兩邊都結束
                if not self.game_over_1:
                    self.game_over_1 = True
                    self.end_time_1 = time.time()
                if not self.game_over_2:
                    self.game_over_2 = True
                    self.end_time_2 = time.time()

        # 速度控制 (每3幀移動一次)
        self.speed_clock += 1
        if self.speed_clock >= 3:
            self.speed_clock = 0
            
            # --- 左側更新 ---
            if not self.game_over_1:
                h1 = self._move_entity(self.snake_1, self.food_1, self.bomb_1, self.agent_1, self.human_next_dir)
                self.bomb_1_hits += h1
                # 碰撞檢查
                if self.snake_1.check_collision(self.walls):
                    self.game_over_1 = True
                    self.end_time_1 = time.time()

            # --- 右側更新 ---
            if not self.game_over_2:
                h2 = self._move_entity(self.snake_2, self.food_2, self.bomb_2, self.agent_2, None)
                self.bomb_2_hits += h2
                # 碰撞檢查
                if self.snake_2.check_collision(self.walls):
                    self.game_over_2 = True
                    self.end_time_2 = time.time()

    def _draw(self):
        """繪製畫面"""
        self.screen.fill(BGCOLOR)
        
        # 分隔牆
        pygame.draw.rect(self.screen, (128, 128, 128), (HALF_WIDTH, 0, SEPARATOR_WIDTH, SCREENHEIGHT))
        
        # 左側
        self.draw_grid(0)
        self.snake_1.draw(self.screen)
        self.food_1.draw(self.screen)
        if self.bomb_1: self.bomb_1.draw(self.screen)
        
        # 右側
        self.draw_grid(HALF_WIDTH + SEPARATOR_WIDTH) 
        self.snake_2.draw(self.screen)
        self.food_2.draw(self.screen)
        if self.bomb_2: self.bomb_2.draw(self.screen)
        
        # 繪製地圖牆壁 (簡單示範：畫在左側，若要對稱需畫兩次)
        for w in self.walls:
            # 畫左邊
            x = w['x'] * CELLSIZE
            y = w['y'] * CELLSIZE
            pygame.draw.rect(self.screen, (100, 100, 100), (x, y, CELLSIZE, CELLSIZE))
            # 畫右邊 (鏡像或複製)
            x2 = w['x'] * CELLSIZE + HALF_WIDTH + SEPARATOR_WIDTH
            pygame.draw.rect(self.screen, (100, 100, 100), (x2, y, CELLSIZE, CELLSIZE))

        # 繪製 Game Over 遮罩 (如果該玩家已死亡)
        if self.game_over_1:
            self._draw_overlay(0, self.snake_1, self.bomb_1_hits, self.end_time_1)
        if self.game_over_2:
            self._draw_overlay(HALF_WIDTH + SEPARATOR_WIDTH, self.snake_2, self.bomb_2_hits, self.end_time_2)

        # 如果雙方都結束，顯示提示訊息
        if self.game_over_1 and self.game_over_2:
            hint = self.font.render('按 ESC 返回選單', True, (255, 255, 255))
            self.screen.blit(hint, hint.get_rect(center=(SCREENWIDTH/2, SCREENHEIGHT - 50)))

        self.show_score()
        self.show_time()
        pygame.display.update()

    def run(self):
        # 遊戲開始前的倒數
        for countdown in [3, 2, 1]:
            self.show_countdown(countdown)
            time.sleep(1)
        
        self.start_time = time.time()
        self.speed_clock = 0
        
        while self.running:
            self._handle_events()
            
            # 持續更新與繪製，直到使用者按 ESC
            self._update()
            self._draw()
            
            self.clock.tick(FPS)

# --- 選單系統 ---

def run_map_editor():
    '''地圖編輯器：讓玩家繪製障礙物並存檔'''
    # 切換視窗大小為半屏 (單邊地圖大小)
    screen = pygame.display.set_mode((HALF_WIDTH, SCREENHEIGHT))
    pygame.display.set_caption('地圖編輯器 (左鍵:畫牆, 右鍵:擦除, S:存檔, ESC:離開)')
    clock = pygame.time.Clock()
    
    walls = set()
    # 嘗試載入現有地圖
    if os.path.exists('custom_map.json'):
        try:
            with open('custom_map.json', 'r') as f:
                data = json.load(f)
                for w in data:
                    walls.add((w['x'], w['y']))
        except:
            print("讀取舊地圖失敗，將建立新地圖")

    running = True
    while running:
        clock.tick(60) # 編輯器可以用較高 FPS 讓操作更順暢
        
        # 處理輸入
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_s:
                    # 存檔
                    wall_list = [{'x': x, 'y': y} for x, y in walls]
                    with open('custom_map.json', 'w') as f:
                        json.dump(wall_list, f)
                    pygame.display.set_caption('地圖已儲存! (按 ESC 離開)')
        
        # 滑鼠繪圖邏輯
        buttons = pygame.mouse.get_pressed()
        if buttons[0] or buttons[2]: # 左鍵或右鍵
            mx, my = pygame.mouse.get_pos()
            gx, gy = mx // CELLSIZE, my // CELLSIZE
            if 0 <= gx < MATRIX_W and 0 <= gy < MATRIX_H:
                if buttons[0]: # 左鍵加入牆壁
                    walls.add((gx, gy))
                else: # 右鍵移除牆壁
                    if (gx, gy) in walls:
                        walls.remove((gx, gy))

        # 繪製畫面
        screen.fill(BGCOLOR)
        # 畫網格
        for x in range(0, HALF_WIDTH, CELLSIZE):
            pygame.draw.line(screen, (40, 40, 40), (x, 0), (x, SCREENHEIGHT))
        for y in range(0, SCREENHEIGHT, CELLSIZE):
            pygame.draw.line(screen, (40, 40, 40), (0, y), (HALF_WIDTH, y))
        # 畫牆壁
        for w in walls:
            rect = pygame.Rect(w[0] * CELLSIZE, w[1] * CELLSIZE, CELLSIZE, CELLSIZE)
            pygame.draw.rect(screen, (100, 100, 100), rect)
            
        pygame.display.update()

    # 離開編輯器後，恢復原本視窗大小給選單使用
    pygame.display.set_mode((SCREENWIDTH, SCREENHEIGHT))
    pygame.display.set_caption('貪食蛇 AI 控制台')

def start_the_game(player_selector, ai_selector, time_selector, env_selector, map_selector):
    # 取得 AI 模式和時間限制
    player_mode = player_selector.get_value()[0][1]
    ai_mode = ai_selector.get_value()[0][1]
    time_value = time_selector.get_value()[0]
    env_mode = env_selector.get_value()[0][1]
    map_mode = map_selector.get_value()[0][1]

    # time_value 是一個元組 (label, value)
    # 時間對應: 無限 -> None, 其他 -> 秒數
    if isinstance(time_value, tuple):
        time_option = time_value[1]  # 取得第二個元素 (value)
    else:
        time_option = time_value
    
    if time_option == "無限時間":
        time_limit = None
    else:
        # 從字符串提取分鐘數，如 "1分鐘" -> 1
        minutes = int(time_option.split('分')[0])
        time_limit = minutes * 60  # 轉換為秒
    # 啟動遊戲迴圈
    game = Game(player_mode, ai_mode, env_mode, map_mode, time_limit=time_limit)
    game.run()
    # 遊戲結束後返回這裡，選單會繼續運行

def main():
    pygame.init()
    surface = pygame.display.set_mode((SCREENWIDTH, SCREENHEIGHT))
    pygame.display.set_caption('貪食蛇 AI 控制台')

    # 設定中文字體
    font_path = pygame.font.match_font('microsoftjhenghei')
    if font_path is None:
        font_path = pygame_menu.font.FONT_OPEN_SANS

    my_theme = pygame_menu.themes.THEME_BLUE.copy()
    my_theme.title_font = font_path
    my_theme.widget_font = font_path
    my_theme.widget_font_size = 30

    menu = pygame_menu.Menu('貪食蛇 AI 控制台', SCREENWIDTH, SCREENHEIGHT, theme=my_theme)

    #繪製地圖，產生地圖的半邊可以讓我像小畫家
    menu.add.button('繪製地圖', run_map_editor)
    # 加入繪製地圖
    makeMap_selector = menu.add.selector('地圖模式: ', [('預設無障礙', 1), ('隨機障礙', 2),('匯入客製化地圖', 3)], id='map_select')

    # 加入 AI 選擇器
    ai_selector = menu.add.selector('選擇 AI 大腦：', [('BFS 搜尋', 1), ('DQN 強化學習', 2), ('貪婪演算法', 3)], id='ai_select')
    
    player_selector=menu.add.selector('選擇玩家角色：',[('人類玩家',1),('BFS 搜尋', 2), ('DQN 強化學習', 3), ('貪婪演算法', 4)], 
                                    id='player_select') 

    #加入環境選擇器
    env_selector = menu.add.selector('選擇遊戲環境:',[('無炸彈',1),('有炸彈',2)],id='env_select')

    # 加入時間倒數選擇器
    time_selector = menu.add.selector('遊戲時間：',[('無限時間', '無限時間'), ('1分鐘', '1分鐘'), ('3分鐘', '3分鐘'), ('5分鐘', '5分鐘'),
                                      ('10分鐘', '10分鐘')],
                                     id='time_select')
    
    menu.add.button('開始遊戲', lambda: start_the_game(player_selector, ai_selector, time_selector, env_selector, makeMap_selector))
    
    menu.add.button('離開', pygame_menu.events.EXIT)

    menu.mainloop(surface)

if __name__ == '__main__':
    main()