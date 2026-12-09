#include "../src/tokenizer.h"
#include <cstdio>
#include <iostream>
#include <string>
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: toktool tokenizer.json [enc|dec]\n"); return 2; }
    Tokenizer tk(argv[1]);
    const std::string mode = argc > 2 ? argv[2] : "dec";
    if (mode == "enc") {
        std::string s, all; while (std::getline(std::cin, s)) all += (all.empty() ? "" : "\n") + s;
        for (int id : tk.encode(all)) printf("%d\n", id);
    } else {
        int id; while (scanf("%d", &id) == 1) { std::string p = tk.piece(id); fwrite(p.data(), 1, p.size(), stdout); }
    }
    return 0;
}
