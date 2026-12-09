/*
 * text.c
 *
 * Reading of text files (the coefficient files of shc.c and gfc.c): lines, tokens,
 * numbers, and the message of an error
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <ctype.h>
#include <locale.h>

#include "potsynth_internal.h"

/*
potsynth_read_line()
  Read the next line of a text file that is not blank and is not a comment

Inputs: fp      - file
        line    - (output) line, length size
        size    - length of line
        comment - a line that starts with this character is skipped, or 0: none
        lineno  - (input/output) number of the line read

Return: 0 on success, -1 at the end of the file (or at a read error: ferror()),
        1 if a line is longer than size - 1
*/

int
potsynth_read_line(FILE * fp, char * line, const size_t size, const char comment, size_t * lineno)
{
  while (fgets(line, (int) size, fp) != NULL)
    {
      const size_t len = strlen(line);
      const char * p = line;

      ++(*lineno);

      if (len == size - 1 && line[len - 1] != '\n' && !feof(fp))
        return 1;

      while (*p && isspace((unsigned char) *p))
        ++p;

      if (*p == '\0' || (comment != 0 && line[0] == comment))
        continue;

      return 0;
    }

  return -1;
}

/*
potsynth_token()
  Extract the next token of a line (separated by white space)

Inputs: p    - position in the line
        tok  - (output) token, length size; empty at the end of the line. A token
               that does not fit is cut, and ends in '?' so that it is not read as
               a number
        size - length of tok

Return: position after the token
*/

const char *
potsynth_token(const char * p, char * tok, const size_t size)
{
  size_t n = 0;
  int cut = 0;

  while (*p && isspace((unsigned char) *p))
    ++p;

  while (*p && !isspace((unsigned char) *p))
    {
      if (n < size - 1)
        tok[n++] = *p;
      else
        cut = 1;

      ++p;
    }

  if (cut)
    tok[n - 1] = '?';

  tok[n] = '\0';

  return p;
}

/*
potsynth_parse_long()
  Convert a token to an integer

Inputs: tok - token
        v   - (output) value

Return: 0 on success, 1 if the token is not a decimal integer
*/

int
potsynth_parse_long(const char * tok, long * v)
{
  char * end;

  *v = strtol(tok, &end, 10);

  return (*tok == '\0' || *end != '\0');
}

/*
potsynth_parse_double()
  Convert a token of a text file to double, whatever the locale of the
program: the decimal point of the token is '.', and Fortran exponents (D or d)
are accepted

Inputs: tok - token (null-terminated, without white space)
        x   - (output) value

Return: 0 on success, 1 if the token is not a number

Notes:
1) strtod() expects the decimal point of the current locale (LC_NUMERIC),
which a host program may have set to a comma. The point of the token is
replaced by the locale's, and a token that contains the locale's own decimal
character is not a number (so that "1,5" is refused in every locale)

2) In the C locale the value is that of strtod() of the token
*/

int
potsynth_parse_double(const char * tok, double * x)
{
  char buf[128];
  const struct lconv * lc = localeconv();
  const char * dp = (lc != NULL && lc->decimal_point != NULL && lc->decimal_point[0] != '\0') ?
                    lc->decimal_point : ".";
  const size_t ndp = strlen(dp);
  char * end;
  size_t i, n = 0;

  if (tok[0] == '\0' || (strcmp(dp, ".") != 0 && strstr(tok, dp) != NULL))
    return 1;

  for (i = 0; tok[i] != '\0'; ++i)
    {
      if (n + ndp >= sizeof(buf))
        return 1;

      if (tok[i] == '.')
        {
          memcpy(buf + n, dp, ndp);
          n += ndp;
        }
      else
        {
          buf[n++] = (tok[i] == 'D' || tok[i] == 'd') ? 'e' : tok[i];
        }
    }

  buf[n] = '\0';

  *x = strtod(buf, &end);

  return (*end != '\0');
}

/*
potsynth_message()
  Write the message of an error and return its code, so that a reader can leave
with one statement and its caller reports the error once

Inputs: msg  - (output) message, length size
        size - length of msg
        code - error code
        fmt  - format and arguments, as printf()

Return: code
*/

int
potsynth_message(char * msg, const size_t size, const int code, const char * fmt, ...)
{
  va_list ap;

  va_start(ap, fmt);
  vsnprintf(msg, size, fmt, ap);
  va_end(ap);

  return code;
}
