// Stand-in for the parts of DDImage that node.cpp uses, to time the node outside Nuke.
#pragma once
#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
namespace DD { namespace Image {
enum Channel { Chan_Black=0, Chan_Red, Chan_Green, Chan_Blue, Chan_Alpha, Chan_Z, Chan_DeepFront, Chan_DeepBack };
struct ChannelSet { uint32_t m=0; ChannelSet(){} ChannelSet(Channel c):m(c?1u<<c:0){} struct Raw{uint32_t m;}; ChannelSet(Raw r):m(r.m){}
 bool contains(Channel c)const{return m>>c&1;} bool empty()const{return !m;} int size()const{return __builtin_popcount(m);}
 ChannelSet&operator+=(const ChannelSet&o){m|=o.m;return*this;} ChannelSet&operator-=(const ChannelSet&o){m&=~o.m;return*this;} ChannelSet&operator&=(const ChannelSet&o){m&=o.m;return*this;}
 Channel first()const{return m?Channel(__builtin_ctz(m)):Chan_Black;} Channel next(Channel c)const{uint32_t r=m&~((2u<<c)-1);return r?Channel(__builtin_ctz(r)):Chan_Black;}
 struct Each{const ChannelSet*s;Channel c; Channel operator*()const{return c;} Each&operator++(){c=s->next(c);return*this;} bool operator!=(const Each&o)const{return c!=o.c;}}; Each begin()const{return{this,first()};} Each end()const{return{this,Chan_Black};} };
typedef ChannelSet ChannelMask; typedef ChannelSet ChannelMap;
const ChannelSet Mask_None, Mask_RGBA(ChannelSet::Raw{30}), Mask_Z(ChannelSet::Raw{32}), Mask_Deep(ChannelSet::Raw{192});
#define foreach(V,S) for(Channel V=(S).first();V;V=(S).next(V))
inline const char*getName(Channel){return "z";}
struct Box { int x_=0,y_=0,r_=0,t_=0; Box(){} Box(int x,int y,int r,int t):x_(x),y_(y),r_(r),t_(t){} int x()const{return x_;}int y()const{return y_;}int r()const{return r_;}int t()const{return t_;}int w()const{return r_-x_;}int h()const{return t_-y_;}
 void intersect(const Box&b){x_=std::max(x_,b.x_);y_=std::max(y_,b.y_);r_=std::min(r_,b.r_);t_=std::min(t_,b.t_);} void merge(const Box&b){x_=std::min(x_,b.x_);y_=std::min(y_,b.y_);r_=std::max(r_,b.r_);t_=std::max(t_,b.t_);} void expand(int n){x_-=n;y_-=n;r_+=n;t_+=n;} };
struct Format:Box{ double pixel_aspect()const{return 1;} int width()const{return w();} int height()const{return h();} double center_x()const{return (x()+r())/2.;} double center_y()const{return (y()+t())/2.;} };
struct Formats{}; struct Info{ Box b; ChannelSet c; Format f; const Box&box()const{return b;} const ChannelSet&channels()const{return c;} void channels(const ChannelSet&s){c=s;} const Format&format()const{return f;} void set(const Box&x){b=x;} void setFormats(Formats){} Formats formats()const{return{};} void first_frame(int){} void last_frame(int){} int firstFrame()const{return 1;} int lastFrame()const{return 1;} void black_outside(bool){} };
typedef Info DeepInfo;
struct ImagePlane { Box b; bool packed_; ChannelSet c; int n; std::vector<float> d;
 ImagePlane(const Box&b,bool p,ChannelSet c):b(b),packed_(p),c(c),n(c.size()){} const Box&bounds()const{return b;} const ChannelSet&channels()const{return c;} bool packed()const{return packed_;} int nComps()const{return n;}
 void makeWritable(){if(d.empty())d.resize(size_t(b.w())*b.h()*n);} float*writable(){makeWritable();return d.data();} const float*readable()const{return d.data();}
 int chanNo(Channel z)const{int i=0;foreach(k,c){if(k==z)return i;++i;}return -1;} int colStride()const{return packed_?n:1;} int rowStride()const{return packed_?n*b.w():b.w();} int64_t chanStride()const{return packed_?1:int64_t(b.w())*b.h();}
 const float&at(int x,int y,int z)const{return d[(y-b.y())*int64_t(rowStride())+(x-b.x())*int64_t(colStride())+z*chanStride()];} float&writableAt(int x,int y,int z){return const_cast<float&>(at(x,y,z));}
 void fillChannel(Channel z,float v){int k=chanNo(z);for(int y=b.y();y<b.t();++y)for(int x=b.x();x<b.r();++x)writableAt(x,y,k)=v;} };
struct DeepPixel { enum Ordering{eUnordered,eZAscending}; const ChannelMap&c; const float*d; size_t n; std::vector<size_t> order;
 size_t getSampleCount()const{return n;} const ChannelMap&channels()const{return c;}
 const float&getUnorderedSample(size_t i,Channel z)const{static const float zero=0; if(!c.contains(z))return zero; return d[i*6+(z==Chan_DeepFront?4:z==Chan_DeepBack?5:int(z)-1)];} const float*data()const{return d;} };
extern const float*g_data; extern const uint64_t*g_start; extern int g_w,g_h; extern double g_first,g_last; double now();
struct DeepPlane { ChannelMap c=ChannelSet(ChannelSet::Raw{222}); DeepPixel getPixel(int y,int x)const{size_t i=size_t(g_h-1-y)*g_w+x;return DeepPixel{c,g_data+g_start[i]*6,size_t(g_start[i+1]-g_start[i]),{}};} const ChannelMap&channels()const{return c;} };
struct DeepOutPixel{ void clear(){} DeepPixel getPixel(const ChannelMap&c,DeepPixel::Ordering)const{return DeepPixel{c,nullptr,0,{}};} };
inline void CombineOverlappingSamples(const ChannelMap&,const DeepPixel&,DeepOutPixel&){}
// The real one looks for overlaps and the shots hold next to none: look, and answer no.
__attribute__((noinline)) inline bool DetectOverlappingSamples(const DeepPixel&p){ volatile bool any=false; for(size_t i=1;i<p.n;++i) if(p.d[i*6+4]<p.d[i*6-1]) any=true; (void)any; return false; }
struct Op; struct Knob { enum{STARTLINE}; static Knob showPanel,inputChange; bool is(const char*)const{return false;} void enable(bool){} void visible(bool){} void set_value(double){} };
struct Knob_Callback_{ bool makeKnobs()const{return false;} }; typedef Knob_Callback_&Knob_Callback;
struct IRange{IRange(double,double){}};
#define K(N) template<class...A> void N(A&&...){}
K(Named_Text_knob)K(Bool_knob)K(SetFlags)K(ClearFlags)K(Tooltip)K(Input_ChannelSet_knob)K(Enumeration_knob)K(Divider)K(InputOnly_Channel_knob)K(Float_knob)K(XY_knob)K(Tab_knob)K(Int_knob)K(PyScript_knob)K(BeginClosedGroup)K(EndGroup)
#undef K
struct Node{}; struct OutputContext{double scale_x()const{return 1;}};
struct Op { bool stop=false; Op*in[4]={}; virtual ~Op(){} bool aborted()const{return stop;} void validate(bool){} Op*input(int i)const{return in[i];} };
struct Description{ template<class...A>Description(A&&...){} };
struct Iop:Op { typedef Description Desc; struct Description{template<class...A>Description(A&&...){}}; Info info_; const Info&info()const{return info_;} const ChannelSet&channels()const{return info_.c;} void fetchPlane(ImagePlane&p){p.makeWritable(); const Box&b=p.b; for(int y=b.y();y<b.t();++y)for(int x=b.x();x<b.r();++x)for(int c=0;c<p.n;++c){double u=(x+.5)/b.w()*2-1,v=(y+.5)/b.h()*2-1; p.writableAt(x,y,c)=u*u+v*v<1?((u+.3)*(u+.3)+v*v<.1?.3f:1.f):0.f;}} void request(int,int,int,int,ChannelSet,int){} float at(int,int,Channel){return 0;} };
struct DeepOp:Op { DeepInfo i; const DeepInfo&deepInfo()const{return i;} void deepRequest(Box,ChannelSet){} bool deepEngine(const Box&,const ChannelSet&,DeepPlane&){ return true; } };
struct CameraOp:Op{double focalLength()const{return 0;}double horizontalAperture()const{return 0;}};
struct RequestOutput{ template<class...A>void request(A&&...){} };
struct PlanarIop:Iop { Iop none; Knob k; std::string message; PlanarIop(Node*){} virtual ~PlanarIop(){}
 void inputs(int){} void slowness(int){} void copy_info(){} void set_out_channels(ChannelSet){} void*node_input(int i)const{return in[i];} Iop&input0()const{return in[0]?*static_cast<Iop*>(in[0]):const_cast<Iop&>(none);} Iop*input(int i)const{return static_cast<Iop*>(in[i]);} OutputContext outputContext()const{return{};} Knob*knob(const char*){return&k;}
 void error(const char*f,...){char b[600];va_list a;va_start(a,f);vsnprintf(b,600,f,a);va_end(a);message=b;}
 virtual const char*Class()const=0; virtual const char*node_help()const=0; virtual int minimum_inputs()const{return 0;} virtual int maximum_inputs()const{return 0;} virtual int optional_input()const{return 0;} virtual const char*input_label(int,char*)const{return "";} virtual bool test_input(int,Op*)const{return true;} virtual Op*default_input(int)const{return nullptr;} virtual void knobs(Knob_Callback){} virtual int knob_changed(Knob*){return 0;}
 virtual void _validate(bool)=0; virtual void getRequests(const Box&,const ChannelSet&,int,RequestOutput&)const=0; virtual void renderStripe(ImagePlane&)=0; };
struct Thread { static unsigned numThreads,numCPUs; typedef void(*F)(unsigned,unsigned,void*); static std::mutex m; static std::vector<std::pair<void*,std::thread>> v;
 static bool spawn(F f,unsigned n,void*d){std::lock_guard<std::mutex> l(m); for(unsigned i=0;i<n;++i)v.emplace_back(d,std::thread(f,i,n,d));return true;}
 static void wait(void*d){std::vector<std::thread> mine;{std::lock_guard<std::mutex> l(m);for(auto&t:v)if(t.first==d)mine.push_back(std::move(t.second));v.erase(std::remove_if(v.begin(),v.end(),[&](auto&t){return t.first==d;}),v.end());}for(auto&t:mine)t.join();} };
}}
