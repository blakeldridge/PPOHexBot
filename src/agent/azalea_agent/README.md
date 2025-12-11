### This file contains information of using Azalea agent
##### Created by w45242hy


## Note
- The agent will be run as a docker container


## Use Agent
- Bulid docker image
    - Make sure you are at the **root level** of the source code, i.e. ```azalea-src/```
    ```sh
    docker build -t azalea-agent .
    ```
- Run docker container
    - Make sure you are at the **root level** of the project, i.e. ```comp34111-hex-gaming/```
    ```sh
    docker run --rm -dit -v ./data/model:/app/models --name azalea-agent azalea-agent
    ```
    ```ps
    docker run --rm -dit -v .\data\model:/app/models --name azalea-agent azalea-agent
    ```