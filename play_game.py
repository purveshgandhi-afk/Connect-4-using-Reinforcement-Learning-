import numpy as np
import pygame
import sys
from game import get_init_board, place_piece, get_valid_moves, is_board_full, is_win
from view_board import draw_board
from mcts import Node, dummy_model_predict, num_simulations

def run_mcts(board, player):
    """Run MCTS from current board state and return best move"""
    root = Node(prior=0, turn=player, state=board)
    
    # expand the root
    value, action_probs = dummy_model_predict(root.state)
    root.expand(action_probs=action_probs)
    
    # iterate through simulations
    for _ in range(num_simulations):
        node = root
        search_path = [node]
        # select next child until we reach an unexpanded node
        while len(node.children) > 0:
            action, node = node.select_child()
            search_path.append(node)

        value = None
        # calculate value once we reach a leaf node
        if is_board_full(board=node.state):
            value = 0
        if is_win(board=node.state, player=1):
            value = 1
        if is_win(board=node.state, player=-1):
            value = -1

        if value is None:
            # if game is not over, get value from network and expand
            value, action_probs = dummy_model_predict(node.state)
            node.expand(action_probs)

        # back up the value
        for node in search_path:
            node.value += value
            node.visits += 1
    
    # Select best move based on visits
    best_action = max(root.children, key=lambda action: root.children[action].visits)
    return best_action

def play_game():
    """Interactive Connect 4 game against MCTS bot"""
    pygame.init()
    screen = pygame.display.set_mode((700, 700))
    pygame.display.set_caption("Connect 4 - vs Bot (Blue=You, Yellow=Bot)")
    
    board = get_init_board()
    player = 1  # Human player is 1 (blue)
    bot = -1    # Bot is -1 (yellow)
    
    print("\n" + "="*50)
    print("CONNECT 4 - vs Bot")
    print("="*50)
    print("You are BLUE (1), Bot is YELLOW (-1)")
    print("Enter column number (0-6) to place your piece")
    print("="*50 + "\n")
    
    game_over = False
    winner = None
    
    while not game_over:
        draw_board(screen, board)
        
        # Player's turn
        valid_input = False
        while not valid_input:
            try:
                column = int(input("Your turn - Enter column (0-6): "))
                valid_moves = get_valid_moves(board)
                
                if column < 0 or column > 6:
                    print("Invalid! Column must be 0-6")
                    continue
                if valid_moves[column] == 0:
                    print("Invalid! Column is full")
                    continue
                    
                board = place_piece(board, player, column)
                print(f"You placed at column {column}\n")
                valid_input = True
                
            except ValueError:
                print("Invalid input! Enter a number 0-6")
        
        draw_board(screen, board)
        
        # Check if player won
        if is_win(board, player):
            print(" YOU WIN! Congratulations!")
            game_over = True
            winner = player
            break
        
        # Check if board full
        if is_board_full(board):
            print(" DRAW GAME!")
            game_over = True
            break
        
        # Bot's turn
        print("Bot is thinking...")
        valid_moves = get_valid_moves(board)
        
        if sum(valid_moves) == 0:
            print("No valid moves for bot - DRAW!")
            game_over = True
            break
        
        bot_move = run_mcts(board, bot)
        board = place_piece(board, bot, bot_move)
        print(f"Bot placed at column {bot_move}\n")
        
        draw_board(screen, board)
        
        # Check if bot won
        if is_win(board, bot):
            print(" BOT WINS! Better luck next time!")
            game_over = True
            winner = bot
            break
        
        # Check if board full
        if is_board_full(board):
            print("DRAW GAME!")
            game_over = True
            break
    
    print("\n" + "="*50)
    print("GAME OVER")
    print("="*50)
    
    # Keep window open until closed
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
        draw_board(screen, board)

if __name__ == "__main__":
    play_game()
