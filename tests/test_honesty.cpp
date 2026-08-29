#include "haql/cli/cli.h"
#include <fstream>
#include <iostream>
#include <string>

using namespace haql;

int failures = 0;
void check(bool c, const char* msg){ if(!c){ std::cerr<<"FAIL: "<<msg<<"\n"; ++failures; } }

int main(){
 // 1) Default must be IDW ON (honest but circular) — if this flips silently, benchmark table lies
 {
   ParsedArgs a;
   // default constructed should have disable_idw == false (IDW ON)
   check(a.disable_idw == false, "default disable_idw should be false (IDW ON, circular)");
   // explicit --disable-idw should flip it
   const char* argv[] = {"haql-rs", "run", "--disable-idw"};
   auto b = parse_args(3, const_cast<char**>(argv));
   check(b.disable_idw == true, "--disable-idw parses to true");
 }
 // 2) README must contain honesty disclosure
 {
   std::ifstream f("README.md");
   if(!f) f.open("../README.md");
   if(!f) f.open("/home/cakepc/Desktop/workspace/haql/README.md");
   std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
   check(txt.find("IDW-constrained") != std::string::npos, "README must contain IDW-constrained header");
   check(txt.find("physics-only") != std::string::npos, "README must contain physics-only column");
   check(txt.find("Honesty note") != std::string::npos, "README must contain Honesty note");
   check(txt.find("does not yet reproduce") != std::string::npos || txt.find("diverges") != std::string::npos, "README honesty about divergence");
 }
 // 3) CLI help must mention --disable-idw
 {
   // smoke: parse should not throw
   const char* argv[] = {"haql-rs", "run", "--help"};
   auto a = parse_args(3, const_cast<char**>(argv));
   check(a.help == true, "--help sets help");
 }
 if(failures==0) std::cout<<"All honesty tests passed.\n";
 else std::cerr<<failures<<" honesty test(s) FAILED.\n";
 return failures;
}
