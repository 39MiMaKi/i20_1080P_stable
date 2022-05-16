#include "breathClass.h"
#include "breathApi.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

int call_cpp_class_breath()
{
    breathClass brecla;
    brecla.breathDetect();
    printf("##################call_cpp_run_demo ##################\n");
}
// void breath_stop()
// {   
//     #if DRAW_FACE
// 	ST_OsdDeInit();
//     #endif
// }
#ifdef __cplusplus
 }
#endif