#pragma once
#include "opencv2/opencv.hpp"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

class socket_client
{
public:
	socket_client(const int PORT, const char* IP);
	void socket_close();

	int send_data(const char* buff, int len);

private:
	struct sockaddr_in server_addr;
	int socket_of_server;
};

