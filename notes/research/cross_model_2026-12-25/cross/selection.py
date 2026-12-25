def idx(x,policy,cut):
    if policy=='max':return x.argmax(axis=-1)
    return (x>cut).argmax(axis=-1)
