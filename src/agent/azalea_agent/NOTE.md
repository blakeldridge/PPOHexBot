### This file contains useful information related to Azalea
##### Created by w45242hy


## Note
- 


## Command
- Build docker image
    ```sh
    docker build -t azalea-agent .
    ```
- Run docker container
    ```sh
    docker run --rm -dit -v ./data/model:/app/models --name azalea-agent azalea-agent
    ```
    ```ps
    docker run --rm -dit -v .\data\model:/app/models --name azalea-agent azalea-agent
    ```
- Stop docker container
    ```sh
    docker stop <container_id>
    ```
- Remove docker container
    ```sh
    docker rm <container_id>
    ```
- Remove docker image
    ```sh
    docker rmi <image_id>
    ```
- Interact with docker container
    ```sh
    docker exec -it <container_id> /bin/bash
    ```