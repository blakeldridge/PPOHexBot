# Project Plan
### This file contains planning of this project


## Note
- 


## Milestone
1. MVP
    - ### Architecture
        - A gaming interface that invokes our AI model and returns the best move prediction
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
                    - Moves sorted from best to worse
                        - 
                    - Position evaluation
                        - A scalar in the range of ```[-1, 1]``` (```-1``` is bad for AI; ```1``` is good for AI)
            - #### AI Architecture
                - 3 Parts
                    1. Layers that takes the input vector and returns an intermediate vector
                    2. A layer that takes the intermediate vector and return the position evaluation
    - ### File
        - 
    - ## Work Allocation
        - 