from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "sd-legacy/stable-diffusion-v1-5",
    torch_dtype=torch.float32
)

pipe = pipe.to("cpu")

prompt = "a photograph of an astronaut riding a horse"
image = pipe(prompt).images[0]
image.save("imagem_gerada.png")
image.show()
