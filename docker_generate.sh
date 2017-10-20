#! /bin/bash

# Create Docker host
docker-machine create --driver amazonec2 --amazonec2-vpc-id vpc-5eac2b3b --amazonec2-ami ami-ea4eae8c --amazonec2-region ap-northeast-1  --amazonec2-zone a  --amazonec2-root-size 512 --amazonec2-instance-type r4.4xlarge --amazonec2-request-spot-instance --amazonec2-spot-price 1.28 aws-00

# Load configuration for aws-00
eval $(docker-machine env aws-00)

# Create Docker image
docker build ./docker -t kaggle/flowlight
