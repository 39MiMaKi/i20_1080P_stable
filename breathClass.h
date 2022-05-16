#ifndef __BRETHAPI__
#define __BRETHAPI__
#include "opencv2/opencv.hpp"
#include "recorder.h"
#include <fstream>
#include <iostream>
// #include <opencv2/core/core.hpp>
// #include <opencv2/highgui/highgui.hpp>
// #include "opencv2/imgcodecs.hpp"
// #include <opencv2/imgcodecs/imgcodecs.hpp>
#include <mutex>
#include <numeric>
#include <thread>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/types.h>
#include <sys/socket.h>
#include<sys/prctl.h>
#include <netinet/in.h>
#include <arpa/inet.h>


extern "C"
{
// #include "halPtzHandle.h"
}

class breathClass
{
    public:
        int breathDetect();
    private:
        // void breathGetBUf();
};

#endif