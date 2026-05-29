cmake_minimum_required(VERSION 4.0)
project(NN C)

set(CMAKE_C_STANDARD 11)

add_executable(NN main.c
        mat.c
        mat.h
        layer.c
        layer.h
        nn.c
        nn.h
        mnist_viewer.c
        mnist_viewer.h
        mnist_c/mnist_meta.h
        dataset.c
        dataset.h)
