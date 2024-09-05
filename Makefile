# include ../../config.mak
__BREATH_FLAG__ = y
CC=mips-linux-gnu-gcc
CXX=mips-linux-gnu-g++
STRIP = mips-linux-gnu-strip
LD = mips-linux-gnu-ld
AR = mips-linux-gnu-ar

IPCHOME = $(PWD)
CFLAGS += -I$(IPCHOME)/include -I$(IPCHOME) -I$(IPCHOME)/opencv4.5.2/include/opencv4
CFLAGS += -O2 -shared -Wall -fPIC -std=c++11 -muclibc
CXXFLAGS = $(CFLAGS)
LDFLAGS += -L$(IPCHOME)/lib/uclibc -L$(IPCHOME)/opencv4.5.2/lib -L$(IPCHOME)/opencv4.5.2/lib/opencv4/3rdparty
LDFLAGS += -lpthread -lm -lrt -ldl -limp -lalog -lfaceDet_inf -lvenus
LDFLAGS += -lopencv_imgcodecs -lopencv_imgproc -lopencv_objdetect -lopencv_core -lopencv_highgui -lopencv_ml
LDFLAGS += -llibpng -llibtiff -lzlib -llibjpeg-turbo -llibopenjp2 -llibwebp -llibprotobuf
LDFLAGS += -muclibc
LDFLAGS += -lmxu_core

OBJPATH = obj
TARGET = $(IPCHOME)/libcamApp_NV12.so
default: $(TARGET)

SRCDIRS = .
SRCDIRCPP = .
OBJDIRS = $(foreach dir,$(SRCDIRS),$(OBJPATH)/$(dir))
SOURCE = $(foreach dir,$(SRCDIRS),$(wildcard $(dir)/*.c))
ifeq ($(__BREATH_FLAG__),y)
    SOURCE += $(foreach dir,$(SRCDIRCPP),$(wildcard $(dir)/*.cpp))
endif

INCLUDE = $(CFLAGS)
# 获取 .d 文件
DEPS = $(addprefix $(OBJPATH)/, $(patsubst %.c, %.d, $(filter %.c, $(SOURCE))))
#DEPS += $(addprefix $(OBJPATH)/, $(patsubst %.cpp, %.d, $(filter %.cpp, $(SOURCE))))

# 获取 .o 文件
OBJS = $(addprefix $(OBJPATH)/, $(addsuffix .o, $(basename $(SOURCE))))
-include $(DEPS)

# 生成 .d 文件
$(OBJPATH)/%.d: %.c
	$(CC) $(INCLUDE) -MM $< | sed "1{x;s|.*|$@: $<|;G;}" > $(basename $@).d
ifeq ($(__BREATH_FLAG__),y)
$(OBJPATH)/%.d: %.cpp
	$(CXX) $(INCLUDE) -MM $< | sed "1{x;s|.*|$@: $<|;G;}" > $(basename $@).d
endif

# 生成 .o 文件
ifeq ($(__BREATH_FLAG__),y)
$(OBJPATH)/%.o : %.cpp
	$(CXX) -c $(CXXFLAGS) -o $@ $<
endif

$(OBJPATH)/%.o : %.c
	$(CC) -c $(CFLAGS) -o $@ $<

# 生成共享库文件
$(TARGET): $(OBJS)
	$(CXX) -shared -Wall -fPIC -o $@ $^ $(LDFLAGS)
	$(STRIP) $(TARGET)

# 清理目标
clean:
	rm -rf $(TARGET) *.o
	@for d in $(OBJDIRS); do \
		rm -rf $$d/*.o $$d/*.d; \
	done
	mkdir -p $(OBJPATH) $(OBJDIRS)
