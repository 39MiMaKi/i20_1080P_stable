#pragma once

#include <stdio.h>
#include <stdarg.h>
#include <time.h>
#include <pthread.h>

static pthread_mutex_t g_log_mutex = PTHREAD_MUTEX_INITIALIZER;
static FILE *g_log_fp = NULL;

static inline void LOG(const char *fmt, ...)
{
    pthread_mutex_lock(&g_log_mutex);

    if (!g_log_fp) {
        g_log_fp = fopen("/opt/sd/log/mindray_uart.log", "a");
        if (!g_log_fp) {
            pthread_mutex_unlock(&g_log_mutex);
            return;
        }
        setvbuf(g_log_fp, NULL, _IOLBF, 0);
    }

    time_t t = time(NULL);
    struct tm *tm_info = localtime(&t);

    fprintf(g_log_fp,
            "[%04d-%02d-%02d %02d:%02d:%02d] ",
            tm_info->tm_year + 1900,
            tm_info->tm_mon + 1,
            tm_info->tm_mday,
            tm_info->tm_hour,
            tm_info->tm_min,
            tm_info->tm_sec);

    va_list args;
    va_start(args, fmt);
    vfprintf(g_log_fp, fmt, args);
    va_end(args);

    fprintf(g_log_fp, "\n");

    pthread_mutex_unlock(&g_log_mutex);
}
