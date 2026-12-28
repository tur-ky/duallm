using DualLlmPortal;

namespace DualLlmPortal.Tests;

public class GgufMetadataTests
{
    [Fact]
    public void A_mixture_of_experts_model_is_recognised()
    {
        var moe = SyntheticGguf.Read(new()
        {
            ["gemma4.context_length"] = 262144u,
            ["gemma4.embedding_length"] = 2816u,
            ["gemma4.expert_count"] = 128u,
            ["gemma4.expert_used_count"] = 8u,
            ["tokenizer.ggml.tokens"] = new[] { "a" },
        }, "gemma4");

        Assert.True(moe.IsMoe);
        Assert.Equal((128u, 8u), (moe.ExpertCount, moe.ExpertUsedCount));
        Assert.Equal((262144u, 2816u), (moe.TrainingContext, moe.EmbeddingLength));
        Assert.Equal(1u, moe.VocabSize);
        Assert.False(SyntheticGguf.WithPredictionHead().IsMoe);
    }

    [Fact]
    public void Vocab_size_is_read_past_tokenizer_model_strings()
    {
        var metadata = SyntheticGguf.Read(new()
        {
            ["qwen35.context_length"] = 262144u,
            ["qwen35.embedding_length"] = 5120u,
            ["tokenizer.ggml.model"] = "gpt2",
            ["tokenizer.ggml.pre"] = "qwen2",
            ["tokenizer.ggml.tokens"] = new[] { "a", "b", "c", "d" },
        }, "qwen35");

        Assert.Equal(4u, metadata.VocabSize);
        Assert.True(metadata.FileSizeBytes > 0);
    }

    [Fact]
    public void Per_layer_values_count_at_their_largest()
    {
        var metadata = SyntheticGguf.Read(new()
        {
            ["gemma4.context_length"] = 1000u,
            ["gemma4.attention.head_count_kv"] = new[] { 2, 8, 2 },
            ["gemma4.attention.key_length"] = 256u,
            ["gemma4.attention.value_length"] = 128u,
        }, "gemma4");

        Assert.Equal(8 * (256 + 128) * 2, metadata.KvBytesPerTokenPerLayer);
    }

    [Fact]
    public void A_prediction_head_counts_only_when_its_tensors_are_in_the_file()
    {
        var with = SyntheticGguf.WithPredictionHead();
        Assert.True(with.HasBuiltInMtp);
        Assert.False(with.IsMtpSidecar);
        Assert.Equal(2000, with.PredictionLayerBytes);

        // Quantised copies often drop the tensors and keep the key.
        var without = SyntheticGguf.WithPredictionHead(tensorsPresent: false);
        Assert.Equal(1u, without.PredictionLayers);
        Assert.False(without.HasBuiltInMtp);
    }

    [Fact]
    public void A_file_with_nothing_but_the_head_is_a_sidecar()
    {
        var sidecar = SyntheticGguf.Read(
            new() { ["qwen35.block_count"] = 5u, ["qwen35.context_length"] = 1000u, ["qwen35.nextn_predict_layers"] = 1u },
            "qwen35", "blk.4.nextn.eh_proj.weight", "blk.4.attn_q.weight");

        Assert.True(sidecar.IsMtpSidecar);
        Assert.False(sidecar.HasBuiltInMtp);
    }

    [Fact]
    public void An_assistant_reports_the_embedding_length_of_its_target()
    {
        var assistant = SyntheticGguf.Assistant();

        Assert.Equal(2816u, assistant.OutputEmbeddingLength);
        Assert.False(assistant.HasBuiltInMtp);
    }

    [Fact]
    public void A_header_that_breaks_off_keeps_what_was_read_before()
    {
        var bytes = SyntheticGguf.Bytes(
            new() { ["qwen35.context_length"] = 4096u, ["qwen35.block_count"] = 5u, ["qwen35.nextn_predict_layers"] = 1u },
            "qwen35", "blk.0.attn_q.weight", "blk.4.nextn.eh_proj.weight");

        var metadata = SyntheticGguf.ReadBytes(bytes[..^40]);

        Assert.Equal(4096u, metadata!.TrainingContext);
        Assert.False(metadata.HasBuiltInMtp);
        Assert.Null(SyntheticGguf.ReadBytes("not a gguf file"u8.ToArray()));
    }
}
