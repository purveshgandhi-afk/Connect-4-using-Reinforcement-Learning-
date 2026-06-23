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

SQUARESIZE = 100

def get_column_from_click(x):
    return x // SQUARESIZE

def show_message(screen, text):
    font = pygame.font.SysFont("monospace", 28, bold=True)
    label = font.render(text, True, (255, 255, 255))
    screen.fill((30, 30, 30), (0, 0, 700, SQUARESIZE))
    screen.blit(label, (10, 20))
    pygame.display.update()

def play_game():
    """Interactive Connect 4 game against MCTS bot"""
    pygame.init()
    screen = pygame.display.set_mode((700, 700))
    pygame.display.set_caption("Connect 4 - vs Bot (Blue=You, Yellow=Bot)")

    board = get_init_board()
    player = 1  # Human player is 1 (blue)
    bot = -1    # Bot is -1 (yellow)
    game_over = False
    human_turn = True

    draw_board(screen, board)
    show_message(screen, "Your turn — click a column")

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if game_over:
                continue

            if human_turn and event.type == pygame.MOUSEBUTTONDOWN:
                x, _ = event.pos
                column = get_column_from_click(x)
                valid_moves = get_valid_moves(board)

                if column < 0 or column > 6 or valid_moves[column] == 0:
                    show_message(screen, "Invalid column — try again")
                    continue

                board = place_piece(board, player, column)
                draw_board(screen, board)

                if is_win(board, player):
                    show_message(screen, "YOU WIN! Congratulations!")
                    game_over = True
                    continue
                if is_board_full(board):
                    show_message(screen, "DRAW GAME!")
                    game_over = True
                    continue

                human_turn = False
                show_message(screen, "Bot is thinking...")
                pygame.display.update()

        # Bot moves outside the event loop so the screen updates first
        if not game_over and not human_turn:
            bot_move = run_mcts(board, bot)
            board = place_piece(board, bot, bot_move)
            draw_board(screen, board)

            if is_win(board, bot):
                show_message(screen, "BOT WINS! Better luck next time!")
                game_over = True
            elif is_board_full(board):
                show_message(screen, "DRAW GAME!")
                game_over = True
            else:
                show_message(screen, "Your turn — click a column")
            human_turn = True

if __name__ == "__main__":
    play_game()
