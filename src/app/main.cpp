int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "gradcheck";
  if (!strcmp(mode, "gradcheck")) {
    run_gradcheck();
  } else if (!strcmp(mode, "train")) {
    if (argc > 5) {
      fprintf(
          stderr,
          "usage: army [gradcheck | train [small|big] [steps] [corpus] | "
          "chat]\n");
      return 1;
    }
    const char* size = argc > 2 ? argv[2] : "small";
    if (strcmp(size, "small") && strcmp(size, "big")) {
      fprintf(stderr, "size must be 'small' or 'big'\n");
      return 1;
    }
    int steps = 0;
    if (argc > 3) {
      steps = atoi(argv[3]);
      if (steps <= 0) {
        fprintf(stderr, "steps must be a positive integer\n");
        return 1;
      }
    }
    run_train(size, steps, argc > 4 ? argv[4] : "shakespeare.txt");
  } else if (!strcmp(mode, "chat")) {
    run_chat();
  } else {
    fprintf(
        stderr,
        "usage: army [gradcheck | train [small|big] [steps] [corpus] | "
        "chat]\n");
    return 1;
  }
  return 0;
}
