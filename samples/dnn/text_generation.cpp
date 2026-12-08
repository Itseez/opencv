// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

/*
Sample demonstrating cv::dnn::TextGenerationModel for streaming LLM generation,
interactive multi-turn chat with KV-cache reuse, and parallel batched generation.

Example usage:
    Single-prompt streaming:
        ./example_dnn_text_generation --model=qwen2.5/model.onnx --tokenizer=qwen2.5/ \
            --preset=qwen2.5 --prompt="What is OpenCV?"

    Interactive multi-turn chat:
        ./example_dnn_text_generation --model=qwen2.5/model.onnx --tokenizer=qwen2.5/ \
            --preset=qwen2.5 --chat

    Parallel batched generation (semicolon-separated prompts):
        ./example_dnn_text_generation --model=qwen2.5/model.onnx --tokenizer=qwen2.5/ \
            --preset=qwen2.5 --prompts="What is OpenCV?;What is a Kalman filter?"
*/

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

using namespace cv;
using namespace cv::dnn;

namespace {

const char* keys =
    "{ help h             |                 | Print help message. }"
    "{ model m            |                 | Path to causal-LM ONNX model file. }"
    "{ tokenizer t        |                 | Path to tokenizer directory or config.json. }"
    "{ preset             | qwen2.5         | Prompt preset: qwen2.5, gemma3, gpt2, or plain. }"
    "{ prompt             | What is OpenCV? | Single prompt for streaming generation. }"
    "{ prompts            |                 | Semicolon-separated prompts for parallel batched generation. }"
    "{ chat               | false           | Run interactive multi-turn chat reusing the KV-cache. }"
    "{ max_new_tokens     | 128             | Maximum number of new tokens to generate per turn. }"
    "{ temperature        | 0.0             | Sampling temperature (0.0 for greedy decoding). }"
    "{ top_k              | 0               | Top-k filtering (0 disables). }"
    "{ top_p              | 1.0             | Nucleus sampling threshold in (0, 1]. }"
    "{ repetition_penalty | 1.0             | Repetition penalty (> 1.0 penalizes repeated tokens). }"
    "{ seed               | 0               | Random seed for sampling. }"
    "{ no_kv_cache        | false           | Disable KV-cache. }";

std::string formatTurn(const std::string& preset, const std::string& userPrompt, bool firstTurn)
{
    if (preset == "qwen2.5")
    {
        return std::string(firstTurn ? "" : "<|im_end|>\n") +
               "<|im_start|>user\n" + userPrompt + "<|im_end|>\n<|im_start|>assistant\n";
    }
    if (preset == "gemma3")
    {
        return std::string(firstTurn ? "" : "<end_of_turn>\n") +
               "<start_of_turn>user\n" + userPrompt + "<end_of_turn>\n<start_of_turn>model\n";
    }
    return firstTurn ? userPrompt : ("\n" + userPrompt);
}

void applyPresetTokens(TextGenerationModel& model, const std::string& preset)
{
    if (preset == "qwen2.5")
        model.setStopTokens({151645, 151643}).setBosToken(-1);
    else if (preset == "gemma3")
        model.setStopTokens({1, 106}).setBosToken(2);
    else if (preset == "gpt2")
        model.setStopTokens({50256}).setBosToken(-1);
    else
        model.setStopTokens({}).setBosToken(-1);
}

std::vector<std::string> splitSemicolon(const std::string& input)
{
    std::vector<std::string> out;
    std::stringstream ss(input);
    std::string item;
    while (std::getline(ss, item, ';'))
    {
        if (!item.empty())
            out.push_back(item);
    }
    return out;
}

void streamActiveTurn(TextGenerationModel& model)
{
    TickMeter tm;
    tm.start();
    int tokenCount = 0;
    while (!model.isFinished())
    {
        int tokenId = -1;
        std::string piece = model.step(tokenId);
        if (tokenId >= 0)
            ++tokenCount;
        if (!piece.empty())
            std::cout << piece << std::flush;
    }
    tm.stop();
    std::cout << "\n";
    double sec = std::max(tm.getTimeSec(), 1e-9);
    std::cerr << "[" << tokenCount << " tokens | " << (tokenCount / sec) << " tok/s]\n";
}

}  // namespace

int main(int argc, char** argv)
{
    CommandLineParser parser(argc, argv, keys);
    parser.about("Demonstrates cv::dnn::TextGenerationModel for streaming and parallel LLM generation.");
    if (parser.has("help") || argc == 1)
    {
        parser.printMessage();
        return 0;
    }

    std::string modelPath = parser.get<std::string>("model");
    std::string tokenizerPath = parser.get<std::string>("tokenizer");
    std::string preset = parser.get<std::string>("preset");
    if (modelPath.empty() || tokenizerPath.empty())
    {
        std::cerr << "Both --model and --tokenizer are required.\n";
        return 1;
    }

    TextGenerationModel model(modelPath, tokenizerPath, ENGINE_OPENCV);
    applyPresetTokens(model, preset);
    model.setMaxNewTokens(parser.get<int>("max_new_tokens"))
         .setTemperature(parser.get<float>("temperature"))
         .setTopK(parser.get<int>("top_k"))
         .setTopP(parser.get<float>("top_p"))
         .setRepetitionPenalty(parser.get<float>("repetition_penalty"))
         .setSeed(parser.get<int>("seed"))
         .setUseKVCache(!parser.get<bool>("no_kv_cache"));

    if (parser.get<bool>("chat"))
    {
        std::cout << "Interactive chat started. Type 'exit' or 'quit' to stop, '/reset' to clear context.\n";
        bool firstTurn = true;
        std::string line;
        while (true)
        {
            std::cout << "\nUser> " << std::flush;
            if (!std::getline(std::cin, line))
                break;
            if (line.empty())
                continue;
            if (line == "exit" || line == "quit")
                break;
            if (line == "/reset")
            {
                model.reset();
                firstTurn = true;
                std::cout << "Context reset.\n";
                continue;
            }

            std::cout << "Assistant> " << std::flush;
            if (firstTurn)
            {
                model.start(formatTurn(preset, line, true));
                firstTurn = false;
            }
            else
            {
                model.appendPrompt(formatTurn(preset, line, false));
            }
            streamActiveTurn(model);
        }
        return 0;
    }

    std::string promptsArg = parser.get<std::string>("prompts");
    if (!promptsArg.empty())
    {
        std::vector<std::string> rawPrompts = splitSemicolon(promptsArg);
        std::vector<std::string> formatted;
        formatted.reserve(rawPrompts.size());
        for (const std::string& p : rawPrompts)
            formatted.push_back(formatTurn(preset, p, true));

        TickMeter tm;
        tm.start();
        std::vector<std::string> outputs = model.generateBatch(formatted);
        tm.stop();

        for (size_t i = 0; i < rawPrompts.size(); ++i)
        {
            std::cout << "=== Prompt [" << i << "] ===\n"
                      << "Q: " << rawPrompts[i] << "\n"
                      << "A: " << outputs[i] << "\n\n";
        }
        std::cerr << "[Batch of " << rawPrompts.size() << " completed in "
                  << tm.getTimeSec() << "s]\n";
        return 0;
    }

    std::string prompt = formatTurn(preset, parser.get<std::string>("prompt"), true);
    TickMeter tm;
    tm.start();
    model.generate(prompt, [](const std::string& piece) {
        std::cout << piece << std::flush;
        return true;
    });
    tm.stop();
    std::cout << "\n";
    std::cerr << "[" << model.getGeneratedTokenCount() << " tokens | "
              << (model.getGeneratedTokenCount() / std::max(tm.getTimeSec(), 1e-9))
              << " tok/s]\n";
    return 0;
}
