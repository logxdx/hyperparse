# Embeds a text file as a C++ string constant.
#   cmake -DIN=<file> -DOUT=<header> -DNAME=<identifier> -P embed_text.cmake
file(READ "${IN}" content)
string(FIND "${content}" ")HPEMBED\"" clash)
if(NOT clash EQUAL -1)
  message(FATAL_ERROR "${IN} contains the raw-string delimiter )HPEMBED\"")
endif()
file(WRITE "${OUT}.tmp" "// Generated from ${IN} by cmake/embed_text.cmake; edit the source file instead.\n#pragma once\ninline constexpr char ${NAME}[] = R\"HPEMBED(${content})HPEMBED\";\n")
file(COPY_FILE "${OUT}.tmp" "${OUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUT}.tmp")
