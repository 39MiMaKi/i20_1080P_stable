#include "socket_server.h"

socket_server::socket_server(const int port) : running(false), connected(false), connection_status(DISCONNECTED) {
    listen_socket = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_socket < 0) {
        perror("Failed to create socket");
        exit(1);
    }

    memset(&server_addr, 0, sizeof(server_addr));
    server_addr.sin_family = AF_INET;
    server_addr.sin_port = htons(port);
    server_addr.sin_addr.s_addr = INADDR_ANY;

    int optval = 1;
    if (setsockopt(listen_socket, SOL_SOCKET, SO_REUSEADDR, &optval, sizeof(optval)) < 0) {
        perror("Set socket option failed");
        exit(1);
    }

    if (bind(listen_socket, (struct sockaddr*)&server_addr, sizeof(server_addr)) < 0) {
        perror("Bind failed");
        exit(1);
    }

    if (listen(listen_socket, 5) < 0) {
        perror("Listen failed");
        exit(1);
    }
}

socket_server::~socket_server() {
    stop();
    close_all_sockets();
}

void socket_server::run() {
    running = true;
    socklen_t addrlen = sizeof(client_addr);

    while (running) {
        printf("Waiting for client connection...\n");
        client_socket = accept(listen_socket, (struct sockaddr*)&client_addr, &addrlen);
        if (client_socket < 0) {
            perror("Failed to accept client connection");
            continue;
        }
        connection_status = CONNECTED;
        printf("Client connected!\n");
        connected = true;

        while (connected) {
            send_to_i20 data;
            char* bufferPtr = (char*)&data;
            int totalBytesReceived = 0;

            while (totalBytesReceived < sizeof(data)) {
                int bytesReceived = recv(client_socket, bufferPtr + totalBytesReceived, sizeof(data) - totalBytesReceived, MSG_DONTWAIT);
                if (bytesReceived > 0) {
                    totalBytesReceived += bytesReceived;
                }
                else if (bytesReceived == 0) {
                    printf("Client disconnected.\n");
                    connected = false;
                    connection_status = DISCONNECTED;
                    close(client_socket);
                    client_socket = -1;
                    break;
                }
                else if (bytesReceived < 0 && (errno != EAGAIN && errno != EWOULDBLOCK)) {
                    perror("Error receiving data from client");
                    connected = false;
                    connection_status = DISCONNECTED;
                    close(client_socket);
                    client_socket = -1;
                    break;
                }
            }

            if (totalBytesReceived == sizeof(data)) {
                // Successfully read the structure. You can now process the data.
                printf("Received data: exp_time=%d, fps=%d, run_monitoring=%d\n", data.exp_time, data.fps, data.run_monitoring);
            }

            usleep(100000); // Sleep for 100 milliseconds to avoid busy waiting
        }
    }
}


void socket_server::stop() {
    running = false;
    connected = false;
    close_all_sockets();
    on_disconnect = nullptr;  // Reset the callback
}

bool socket_server::is_connected() const {
    return connected;
}

socket_server::ConnectionStatus socket_server::get_connection_status() const {
    return connection_status.load();
}

int socket_server::send_data(const char* buff, int len) {
    if (!connected) {
        std::cerr << "Connection is closed. Data not sent." << std::endl;
        return -1;
    }
    int bytes_sent = send(client_socket, buff, len, 0);
    if (bytes_sent < 0) {
        perror("Error sending data to client");
        connected = false;
        connection_status = DISCONNECTED;
        close(client_socket);
        client_socket = -1;
    }
    return bytes_sent;
}

int socket_server::recv_data(char* buff, int len) {
    if (!connected) return -1;
    int bytes_received = recv(client_socket, buff, len, 0);
    if (bytes_received <= 0) {
        perror("Error receiving data from client");
        connected = false;
        connection_status = DISCONNECTED;
        close(client_socket);
        client_socket = -1;
    }
    return bytes_received;
}

void socket_server::set_disconnect_callback(std::function<void()> callback) {
    on_disconnect = callback;
}

//void socket_server::attempt_reconnect() {
//    // ... [Rest of the attempt_reconnect method]
//}

void socket_server::on_connection_issue() {
    printf("Connection issue detected. Awaiting new connection...\n");
}

void socket_server::close_all_sockets() {
    if (client_socket > 0) {
        close(client_socket);
        client_socket = -1;
    }
    if (listen_socket > 0) {
        close(listen_socket);
        listen_socket = -1;
    }
}
