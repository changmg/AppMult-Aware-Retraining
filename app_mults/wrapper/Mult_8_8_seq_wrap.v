module mult_8x8_seq(clk, in, w, out);


parameter widthIn = 8;
parameter widthW = 8;


input clk;
input [widthIn - 1: 0] in;
input [widthW - 1: 0] w;
output reg [widthIn + widthW - 1: 0] out;


reg [widthIn - 1: 0] in_reg;
reg [widthW - 1: 0] w_reg;
reg [widthIn + widthW - 1: 0] out_reg;


Mult_8_8 Mult_8_8(
    .IN1(in_reg),
    .IN2(w_reg),
    .Out(out_reg)
);


always @(posedge clk)
begin
    in_reg <= in;
    w_reg <= w;
    out <= out_reg;
end


endmodule
