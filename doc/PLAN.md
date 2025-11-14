# Project Plan
### This file contains planning of this project


## Note
- 


## Milestone
1. MVP
    - ### Architecture
        - A game interface that invokes our AI model and returns the best move prediction
            - Literally the code provided by the lecturer
        - An AI model that predicts the best move
            - Able to evaluate board position
            - Able to return the best move
            - This AI model does not care about the **board orientation** nor its **colour**
                - To it, it tries to find the best move such that it can connect from the bottom side to the top side of the grid
                - Data pre-processing is required the AI model can ignore the board orientation and the colour of the pieces
            - Output of AI model contains illegal moves
                - We will do post-processing to filter illegal moves and get the first valid + best move
                - This reduces the workload of AI trying to learn what moves are legal and what moves are illegal
            - #### Input Format
                - A ```N x N``` vector that represents the grid of cells
                - Each vector element can have the following values
                    - ```-1```: Opponent's piece
                    - ```0```: No piece
                    - ```1```: AI's piece
            - #### Output Format
                - 2 parts
                    - Best moves
                        - A list of moves, sorted from best move to worst move
                        - Contain illegal moves
                        - (Maybe) Expect ```N x N``` moves in the output vector
                        - Each move should be in the form of ```[x, y]``` from the AI's perspective
                            - To get the actual coordinates of the move, we need rotate and board back
                    - Position evaluation
                        - A scalar in the range of ```[-1, 1]``` (```-1``` is bad for AI; ```1``` is good for AI)
            - #### AI Architecture
                - 3 Parts
                    1. Layers that takes the input vector and returns an intermediate vector
                    2. A layer that takes the intermediate vector and return the position evaluation
                    3. A layer that takes the intermediate vector and return the list of best moves
    - ### File
        - ```agent_cnn.py```/```agent_mlp.py```
            - The class representing 1 neural network
            - Will be used by ```BotTrainer.py``` for training
            - Containerisation -> can change to different types of AI models in the future
        - ```bot_trainer.py```
            - The class that trains the AI
            - Use **PPO** as a loss (need to dig deeper to get the formula of the loss function)
            - Expect agent instance from ```agnet_cnn.py```
            - Expect opponent instance from ```opponent_generator.py```
            - Train models by playing matches between agent and opponent instances
            - #### Resource
                - [Hex with PPO](https://github.com/c-weis/hexbot)
        - The file for the game interface
        - ```opponent_generator.py```
            - The class that generates instances of opponents so that ```bot_trainer.py``` can use to train the AI
            - Should support different types of opponents
                - #### Example
                    - Alpha-beta minimax
                    - Monte Carlo Tree Search
                    - Pre-trained AI models for Hex
                    - AI agent from [playhex.com](playhex.com)
                        - Might need to create code to fetch from API
                    - A stupid opponent that plays randome moves
            - Need to contain some specific functions, e.g. ```make_move()```, so that ```bot_trainer.py``` can invoke the method to get the move made by the opponent
                - Need to discuss with the person doing ```bot_trainer.py```
    - ## Work Allocation
        - Joe
            - The file for game interface
2. Use Reinforcement Learning, i.e. self-playing, instead of opponent instances (e.g. pre-trained AI models) to train our AI
3. Use Vision Transformer