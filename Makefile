# include ../../config.mak
__BREATH_FLAG__ = y
CC=mips-linux-gnu-gcc
CXX=mips-linux-gnu-g++
STRIP = mips-linux-gnu-strip
LD = mips-linux-gnu-ld
AR = mips-linux-gnu-ar

IPCHOME = $(PWD)
CFLAGS += -I$(IPCHOME)/include
CFLAGS += -I$(IPCHOME)
CFLAGS += -I$(IPCHOME)/opencv4.5.2/include/opencv4

LDFLAGS += -L$(IPCHOME)/lib/uclibc 

LDFLAGS += -L$(IPCHOME)/opencv4.5.2/lib
LDFLAGS += -L$(IPCHOME)/opencv4.5.2/lib/opencv4/3rdparty

LDFLAGS += -lpthread -lm -lrt -ldl 
LDFLAGS += -limp -lalog  -lfaceDet_inf -lvenus

#LDFLAGS += -DSOCKLEN_T=socklen_t -DNO_SSTREAM=1 -D_LARGEFILE_SOURCE=1 -D_FILE_OFFSET_BITS=64 -DBSD=1 -DLOCALE_NOT_USED -DSO_REUSEPORT

# LDFLAGS += -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -lopencv_highgui
#LDFLAGS +=  -lopencv_dnn   -lopencv_imgcodecs  -lopencv_imgproc -lopencv_core -lopencv_highgui  -llibpng -llibtiff -lzlib -llibjpeg-turbo -llibopenjp2  -llibwebp -llibprotobuf 
#LDFLAGS +=    -lopencv_imgcodecs  -lopencv_imgproc -lopencv_core -lopencv_highgui  -llibpng -llibtiff -lzlib -llibjpeg-turbo -llibopenjp2  -llibwebp -llibprotobuf 
LDFLAGS +=    -lopencv_imgcodecs  -lopencv_imgproc  -lopencv_objdetect -lopencv_core -lopencv_highgui -lopencv_ml -llibpng -llibtiff -lzlib -llibjpeg-turbo -llibopenjp2  -llibwebp -llibprotobuf 

#CFLAGS += -static
#CFLAGS += -shared  -Wall -fPIC
CFLAGS += -O2 -shared  -Wall -fPIC
CFLAGS += -std=c++11
 CFLAGS += -g
CXXFLAGS = $(CFLAGS)
CFLAGS += -muclibc
LDFLAGS += -muclibc
OBJPATH	= obj
#TARGET  = $(IPCHOME)/camApp_NV12
TARGET  = $(IPCHOME)/libcamApp_NV12.so
default:$(TARGET)

SRCDIRS = .
SRCDIRCPP = .
OBJDIRS = $(foreach dir,$(SRCDIRS),$(OBJPATH)/$(dir))
SOURCE = $(foreach dir,$(SRCDIRS),$(wildcard $(dir)/*.c))
ifeq ($(__BREATH_FLAG__),y)
	SOURCE += $(foreach dir,$(SRCDIRCPP),$(wildcard $(dir)/*.cpp))
endif

INCLUDE= $(CFLAGS)
# ��ȡ.d�ļ�������
DEPS=$(addprefix $(OBJPATH)/, $(patsubst %.c, %.d, $(filter %.c, $(SOURCE))))
#DEPS+=$(addprefix $(OBJPATH)/, $(patsubst %.cpp, %.d, $(filter %.cpp, $(SOURCE))))

# ��ȡ.o�ļ�������
OBJS=$(addprefix $(OBJPATH)/, $(addsuffix .o, $(basename $(SOURCE))))
-include $(DEPS)
# ����.d�ļ�
$(OBJPATH)/%.d: %.c
	$(CC) $(INCLUDE) -MM $< |\
	sed "1{x;s|.*|$@: $<|;G;}" > $(basename $@).d
ifeq ($(__BREATH_FLAG__),y)
	$(OBJPATH)/%.d: %.cpp
		$(CXX) $(INCLUDE) -MM $< |\
		sed "1{x;s|.*|$@: $<|;G;}" > $(basename $@).d
endif

# ����.o�ļ�
ifeq ($(__BREATH_FLAG__),y)
$(OBJPATH)/%.o : %.cpp
	$(CXX) -c   $(CXXFLAGS) -o $@ $<
endif

$(OBJPATH)/%.o : %.c
	$(CC) -c   $(CFLAGS) -o $@ $<

# ���ӳɿ�ִ���ļ�
$(TARGET): $(OBJS)
	# $(CXX) -s -Wl,--gc-sections -Wall  -o $@  $^ $(LDFLAGS)
	$(CXX) -shared -Wall -fPIC -Wall -o $@  $^ $(LDFLAGS)
	$(STRIP) $(TARGET)
# ifeq ($(__BREATH_FLAG__),y)
# 	$(TARGET): $(OBJS)
# 		$(CXX) -s -Wl,--gc-sections -dead-strip -Wall  -o $@  $^ $(LDFLAGS)
# 		$(STRIP) $(TARGET)
# else
# 	$(TARGET): $(OBJS)
# 		$(CXX) -Wall  -o $@  $^ $(LDFLAGS)
# # $(CC)  -o $@  $^ $(LDFLAGS)
# 		$(STRIP) $(TARGET)
# endif	
# ����
clean:
	rm -rf $(TARGET)
	rm -rf *.o
	@for d in $(OBJDIRS);     \
	 do                   \
		rm -rf  $$d/*.o ;\
		rm -rf  $$d/*.d ;\
	 done	
	mkdir -p $(OBJPATH)
	mkdir -p $(OBJDIRS)

