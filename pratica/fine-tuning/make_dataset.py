"""Gera dataset.csv (texto, rotulo) a partir das frases abaixo."""
import csv
import os

DATA = {
 "entrega": [
  "Quanto tempo demora para o meu pedido chegar?",
  "Como faço para rastrear meu pedido?",
  "Meu pedido está atrasado, o que devo fazer?",
  "Qual o valor do frete para o Nordeste?",
  "Vocês entregam em todo o Brasil?",
  "Posso alterar o endereço de entrega depois de comprar?",
  "O frete é grátis em quais compras?",
  "O entregador não encontrou ninguém em casa, e agora?",
  "Onde vejo o código de rastreamento?",
  "Existe entrega expressa no mesmo dia?",
  "Recebi o aviso de entrega mas não chegou nada.",
  "Qual o prazo de entrega para o CEP 53000-000?",
  "O pedido consta como entregue mas eu não recebi.",
  "Quantas tentativas de entrega a transportadora faz?",
 ],
 "pagamento": [
  "Quais formas de pagamento vocês aceitam?",
  "Posso parcelar a compra no cartão de crédito?",
  "Meu pagamento por Pix não foi confirmado.",
  "Como gerar a segunda via do boleto?",
  "Quanto tempo o boleto leva para compensar?",
  "Meu cartão foi recusado, o que pode ser?",
  "Fui cobrado duas vezes pelo mesmo pedido.",
  "Vocês aceitam vale-alimentação?",
  "Há desconto para pagamento via Pix?",
  "Posso pagar com dois cartões diferentes?",
  "Quando o valor estornado volta para a minha fatura?",
  "Existe juros no parcelamento em 12 vezes?",
  "A nota fiscal chega por e-mail depois do pagamento?",
  "O código Pix expirou, como gero outro?",
 ],
 "troca_devolucao": [
  "Como solicito a troca de um produto?",
  "Qual o prazo para devolver uma compra?",
  "Recebi o produto com defeito, o que faço?",
  "Comprei o tamanho errado, posso trocar?",
  "Quero desistir da compra e receber meu dinheiro de volta.",
  "Quem paga o frete da devolução?",
  "Posso devolver um produto já usado?",
  "Como funciona o direito de arrependimento?",
  "Recebi um item diferente do que pedi.",
  "Em quanto tempo recebo o reembolso após a devolução?",
  "Preciso da embalagem original para trocar?",
  "Posso trocar por um produto de valor maior?",
  "O produto chegou danificado na caixa.",
  "Como imprimo a etiqueta de devolução?",
 ],
 "conta_cadastro": [
  "Como crio uma conta na loja?",
  "Esqueci minha senha, como recupero?",
  "Quero alterar meu e-mail cadastrado.",
  "Como excluo minha conta e meus dados?",
  "Não recebo o e-mail de confirmação do cadastro.",
  "Posso salvar mais de um endereço na conta?",
  "Como ativar a verificação em duas etapas?",
  "Onde vejo o histórico dos meus pedidos?",
  "Meu CPF foi cadastrado errado, como corrijo?",
  "Como paro de receber e-mails promocionais?",
  "Não consigo fazer login no aplicativo.",
  "Posso comprar sem criar um cadastro?",
  "Como atualizo meu telefone de contato?",
  "Minha conta foi bloqueada, o que fazer?",
 ],
 "promocoes_cupons": [
  "Como aplico um cupom de desconto?",
  "O cupom diz que é inválido, por quê?",
  "Quando começa a Black Friday da loja?",
  "Posso acumular dois cupons na mesma compra?",
  "Como funciona o programa de cashback?",
  "Vocês cobrem o preço de um concorrente?",
  "Como recebo o cupom de primeira compra?",
  "O desconto não apareceu no carrinho.",
  "Qual a validade do cupom que recebi?",
  "Quantos pontos preciso para trocar por desconto no clube?",
  "Se o preço baixar depois da compra, tenho reembolso da diferença?",
  "Como participo do clube de pontos?",
  "Os cupons valem para produtos em oferta?",
  "Onde encontro as ofertas do dia?",
 ],
}

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["texto", "rotulo"])
    for rotulo, frases in DATA.items():
        for t in frases:
            w.writerow([t, rotulo])
print("dataset.csv gerado:", sum(len(v) for v in DATA.values()), "exemplos")
