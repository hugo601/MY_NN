//
// Created by me on 2026/5/30.
//

#include "mnist_viewer.h"

#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <assert.h>

#define MNIST_W 28
#define MNIST_H 28
#define SCALE 10

static uint8_t g_pixels[MNIST_W * MNIST_H * 4];
static int g_label = -1;
static size_t g_index = 0;

static LRESULT CALLBACK MnistWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    switch (msg) {
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);

            BITMAPINFO bmi;
            ZeroMemory(&bmi, sizeof(bmi));

            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = MNIST_W;

            /*
                负数高度表示 top-down bitmap。
                这样第 0 行会画在窗口最上面。
            */
            bmi.bmiHeader.biHeight = -MNIST_H;

            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB;

            SetStretchBltMode(hdc, COLORONCOLOR);

            StretchDIBits(
                hdc,
                20, 20,
                MNIST_W * SCALE,
                MNIST_H * SCALE,
                0, 0,
                MNIST_W,
                MNIST_H,
                g_pixels,
                &bmi,
                DIB_RGB_COLORS,
                SRCCOPY
            );

            char text[128];

            if (g_label >= 0) {
                snprintf(text, sizeof(text), "index = %zu, label = %d", g_index, g_label);
            } else {
                snprintf(text, sizeof(text), "index = %zu", g_index);
            }

            TextOutA(hdc, 20, 20 + MNIST_H * SCALE + 15, text, (int)strlen(text));

            EndPaint(hwnd, &ps);
            return 0;
        }

        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;

        default:
            return DefWindowProc(hwnd, msg, wParam, lParam);
    }
}

static void convert_mnist_row_to_pixels(Mat *X, size_t index)
{
    assert(X != NULL);
    assert(X->col == 784);
    assert(index < X->row);

    for (size_t r = 0; r < MNIST_H; r++) {
        for (size_t c = 0; c < MNIST_W; c++) {
            double v = MAT_POS(X, index, r * MNIST_W + c);

            if (v < 0.0) {
                v = 0.0;
            }

            if (v > 1.0) {
                v = 1.0;
            }

            uint8_t gray = (uint8_t)(v * 255.0);

            size_t pos = (r * MNIST_W + c) * 4;

            /*
                Windows 32-bit BI_RGB 通常按 B, G, R, unused 排列。
                灰度图 R=G=B，所以顺序影响不大。
            */
            g_pixels[pos + 0] = gray; // B
            g_pixels[pos + 1] = gray; // G
            g_pixels[pos + 2] = gray; // R
            g_pixels[pos + 3] = 0;    // unused
        }
    }
}

void show_mnist_image_window(Mat *X, size_t index, int label)
{
    convert_mnist_row_to_pixels(X, index);

    g_label = label;
    g_index = index;

    HINSTANCE hInstance = GetModuleHandle(NULL);

    const char *class_name = "MnistViewerWindowClass";

    WNDCLASSA wc;
    ZeroMemory(&wc, sizeof(wc));

    wc.lpfnWndProc = MnistWndProc;
    wc.hInstance = hInstance;
    wc.lpszClassName = class_name;
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);

    RegisterClassA(&wc);

    int win_w = MNIST_W * SCALE + 60;
    int win_h = MNIST_H * SCALE + 100;

    HWND hwnd = CreateWindowExA(
        0,
        class_name,
        "MNIST Viewer",
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        win_w,
        win_h,
        NULL,
        NULL,
        hInstance,
        NULL
    );

    if (hwnd == NULL) {
        fprintf(stderr, "CreateWindowEx failed\n");
        return;
    }

    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);

    MSG msg;

    while (GetMessage(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }
}